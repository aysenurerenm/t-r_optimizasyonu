import os
import math
import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime, timezone

# ===============================
# SABİTLER (ENV ÜZERİNDEN ALINANLAR)
# ===============================
MAX_DEMAND = float(os.environ.get('MAX_DEMAND', 100.0))
MAX_URGENCY = float(os.environ.get('MAX_URGENCY', 5.0))
MAX_AGING = float(os.environ.get('MAX_AGING', 10.0))

# Ana depo koordinatları ve ID
DEPO_LAT = float(os.environ.get('DEPO_LAT', 38.41))
DEPO_LON = float(os.environ.get('DEPO_LON', 27.12))
ANA_DEPO_ID = int(os.environ.get('ANA_DEPO_ID', 16))

# ===============================
# VERİ TABANI BAĞLANTISI
# ===============================
def get_db_connection():
    try:
        conn = psycopg2.connect(
            dbname=os.environ.get('DB_NAME', 'postgres'),
            user=os.environ.get('DB_USER', 'postgres'),
            password=os.environ.get('DB_PASSWORD', '1234'),
            host=os.environ.get('DB_HOST', 'localhost'),
            port=os.environ.get('DB_PORT', '5432')
        )
        return conn
    except Exception as e:
        print(f"❌ Veri tabanına bağlanılamadı: {e}")
        exit(1)

# ===============================
# HAVERSINE
# ===============================
def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1)
        * math.cos(phi2)
        * math.sin(dlambda / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

# ===============================
# VERİ HAZIRLAMA (RAW SQL İLE)
# ===============================
def get_graph_vector_state(depot_id, conn):
    processed_data = []
    current_time = datetime.now(timezone.utc)
    
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        # 1. Beklemedeki talepleri ilgili depo için getir
        # Not: Tablo ve kolon adları PostgreSQL'de büyük/küçük harfe duyarlıysa
        # çift tırnak içinde tam olarak veri tabanındaki gibi yazılmalıdır.
        query_talepler = """
            SELECT 
                i."ihtiyacID", i.ihtiyacmiktar, i."talepZamanı", i."urunID",
                u."Aciliyet", u."urunHacim",
                a.enlem, a.boylam
            FROM "ihtiyac" i
            JOIN "urunler" u ON i."urunID" = u."urunID"
            JOIN "ToplanmaAlanları" a ON i."alanID" = a."alanID"
            WHERE i.ihtiyacdurum = 'Beklemede' AND a."depoID" = %s
        """
        cur.execute(query_talepler, (depot_id,))
        talepler = cur.fetchall()

        for talep in talepler:
            # ACİLİYET
            base_urgency = float(talep['Aciliyet'])
            urgency_norm = base_urgency / MAX_URGENCY

            # BEKLEME SÜRESİ
            # Eğer DB'den timezone'suz geliyorsa UTC'ye çevirip işlem yapın
            talep_zamani = talep['talepZamanı']
            if talep_zamani.tzinfo is None:
                talep_zamani = talep_zamani.replace(tzinfo=timezone.utc)
                
            wait_delta = current_time - talep_zamani
            wait_hours = max(0, wait_delta.total_seconds() / 3600)
            aging_factor = min((1.05 ** wait_hours), MAX_AGING) / MAX_AGING

            # ÖNCELİK (PRIORITY)
            priority = urgency_norm * aging_factor

            # MİKTAR VE HACİM
            amount = float(talep['ihtiyacmiktar'])
            hacim = float(talep['urunHacim']) * amount

            # STOK KONTROL (Bu depo için)
            cur.execute("""
                SELECT "urunMiktar" FROM "depo_urun"
                WHERE "depoID" = %s AND "urunID" = %s
            """, (depot_id, talep['urunID']))
            stok_kaydi = cur.fetchone()

            if not stok_kaydi or float(stok_kaydi['urunMiktar']) < amount:
                # Alternatif depo var mı kontrolü (Ana depo hariç)
                cur.execute("""
                    SELECT 1 FROM "depo_urun"
                    WHERE "urunID" = %s AND "urunMiktar" >= %s AND "depoID" != %s
                    LIMIT 1
                """, (talep['urunID'], amount, ANA_DEPO_ID))
                alternatif_stok = cur.fetchone()
                
                distance_penalty = 2.5 if alternatif_stok else 5.0
            else:
                distance_penalty = 1.0

            # KONUM
            lat = float(talep['enlem'])
            lon = float(talep['boylam'])

            processed_data.append({
                'id': talep['ihtiyacID'],
                'priority': priority,
                'amount': amount,
                'hacim': hacim,
                'distance_penalty': distance_penalty,
                'lat': lat,
                'lon': lon
            })

    return processed_data

# ===============================
# DİNAMİK GREEDY KNAPSACK
# ===============================
def dynamic_greedy_knapsack_selection(processed_data, max_capacity=100, start_lat=DEPO_LAT, start_lon=DEPO_LON):
    remaining_capacity = max_capacity
    selected_items = []
    total_priority = 0
    total_distance = 0

    current_lat = start_lat
    current_lon = start_lon
    unselected_items = list(processed_data)

    while unselected_items and remaining_capacity > 0:
        best_item = None
        best_score = -1
        best_distance = 0

        for item in unselected_items:
            if item['hacim'] <= remaining_capacity:
                dist = haversine_distance(current_lat, current_lon, item['lat'], item['lon'])
                score = (item['priority'] ** 2) / (item['hacim'] * item['distance_penalty'] * (dist + 1))

                if score > best_score:
                    best_score = score
                    best_item = item
                    best_distance = dist

        if best_item is None:
            break

        selected_items.append({
            **best_item,
            'step_distance': best_distance,
            'dynamic_score': best_score
        })

        remaining_capacity -= best_item['hacim']
        total_priority += best_item['priority']
        total_distance += best_distance

        current_lat = best_item['lat']
        current_lon = best_item['lon']
        unselected_items.remove(best_item)

    return {
        'selected_items': selected_items,
        'remaining_capacity': remaining_capacity,
        'total_priority': total_priority,
        'total_distance': total_distance
    }

# ===============================
# RAPOR
# ===============================
def print_results(results):
    print("\n" + "=" * 60)
    print("🚛 DİNAMİK GREEDY ROTA VE SEÇİM SONUCU")
    print("=" * 60)

    selected_items = results['selected_items']

    if len(selected_items) == 0:
        print("❌ Seçilen talep yok (Kapasite yetersiz veya talep yok).")
        return

    route_str = "Depo"
    for item in selected_items:
        route_str += f" -> [ID:{item['id']}]"
    
    print("🗺️  Oluşturulan Rota:")
    print(route_str)
    print("-" * 60)

    for idx, item in enumerate(selected_items, start=1):
        print(f"\n{idx}. Durak (Talep ID: {item['id']})")
        print(f"Priority          : {item['priority']:.4f}")
        print(f"Miktar            : {item['amount']}")
        print(f"Hacim             : {item['hacim']:.2f}")
        print(f"Distance Penalty  : {item['distance_penalty']}")
        print(f"Adım Mesafesi (km): {item['step_distance']:.2f} (Önceki konumdan buraya)")
        print(f"Seçim Skoru       : {item['dynamic_score']:.6f}")

    print("\n" + "=" * 60)
    print(f"✅ Toplam Karşılanan Talep : {len(selected_items)}")
    print(f"✅ Toplam Priority         : {results['total_priority']:.4f}")
    print(f"✅ Toplam Gidilen Mesafe   : {results['total_distance']:.2f} km")
    print(f"✅ Araçta Kalan Kapasite   : {results['remaining_capacity']:.2f}")
    print("=" * 60)

# ===============================
# MAIN
# ===============================
def main():
    depot_id = int(os.environ.get('TARGET_DEPOT_ID', 19))
    truck_capacity = float(os.environ.get('TRUCK_CAPACITY', 100.0))

    print(f"\n📦 Depo ID: {depot_id} | Araç Kapasitesi: {truck_capacity}")

    # Veritabanına bağlan ve veriyi çek
    conn = get_db_connection()
    try:
        processed_data = get_graph_vector_state(depot_id, conn)
    finally:
        conn.close()

    if len(processed_data) == 0:
        print("❌ Veri bulunamadı veya beklemede talep yok.")
        return

    print(f"📊 Bekleyen Toplam Talep Sayısı: {len(processed_data)}")

    results = dynamic_greedy_knapsack_selection(
        processed_data=processed_data,
        max_capacity=truck_capacity,
        start_lat=DEPO_LAT,
        start_lon=DEPO_LON
    )

    print_results(results)

if __name__ == "__main__":
    main()