import os
import sys
import time
import math
import tracemalloc
import pandas as pd
import numpy as np
import torch
import warnings
import random
from unittest.mock import patch, MagicMock

warnings.filterwarnings("ignore", message=".*nested_tensor.*")

# ===============================
# DOSYA KAYIT SİSTEMİ (LOGGER)
# ===============================
class PrintLogger:
    def __init__(self, filename="afet_lojistik_test_raporu.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

# ===============================
# MODÜL İÇE AKTARMA
# ===============================
try:
    import greedy
    import ppo_For_Greedy
    import ppovepointe
    from ppovepointe import PPOAgent, AfetLojistikEnv, GLOBAL_DATA, NODE_DIM 
except ImportError as e:
    print(f"⚠️ Modül import hatası: {e}\nLütfen greedy.py, ppo_For_Greedy.py ve ppovepointe.py dosyalarının aynı dizinde olduğundan emin olun.")
    sys.exit(1)

# ===============================
# YARDIMCI FONKSİYONLAR VE SENARYOLAR
# ===============================
def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = math.sin(math.radians(lat2 - lat1) / 2) ** 2 + \
        math.cos(phi1) * math.cos(phi2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def get_scenario_1_daginik_aciliyet():
    return [
        {'id': 101, 'priority': 0.5, 'hacim': 20, 'distance_penalty': 1.0, 'lat': 38.415, 'lon': 27.125},
        {'id': 102, 'priority': 0.6, 'hacim': 20, 'distance_penalty': 1.0, 'lat': 38.412, 'lon': 27.128},
        {'id': 103, 'priority': 0.4, 'hacim': 20, 'distance_penalty': 1.0, 'lat': 38.408, 'lon': 27.115},
        {'id': 104, 'priority': 0.5, 'hacim': 20, 'distance_penalty': 1.0, 'lat': 38.410, 'lon': 27.118},
        {'id': 105, 'priority': 0.7, 'hacim': 20, 'distance_penalty': 1.0, 'lat': 38.413, 'lon': 27.122},
        {'id': 201, 'priority': 4.8, 'hacim': 30, 'distance_penalty': 1.0, 'lat': 38.600, 'lon': 27.350},
        {'id': 202, 'priority': 5.0, 'hacim': 30, 'distance_penalty': 1.0, 'lat': 38.605, 'lon': 27.355},
        {'id': 203, 'priority': 4.9, 'hacim': 30, 'distance_penalty': 1.0, 'lat': 38.595, 'lon': 27.345},
    ]

def get_scenario_2_knapsack_darbogaz():
    return [
        {'id': 301, 'priority': 4.5, 'hacim': 60, 'distance_penalty': 1.0, 'lat': 38.420, 'lon': 27.130}, 
        {'id': 302, 'priority': 2.0, 'hacim': 50, 'distance_penalty': 1.0, 'lat': 38.415, 'lon': 27.125}, 
        {'id': 303, 'priority': 4.0, 'hacim': 40, 'distance_penalty': 1.0, 'lat': 38.425, 'lon': 27.135}, 
    ]

def get_scenario_3_greedy_tuzagi():
    return [
        {'id': 401, 'priority': 9.9, 'hacim': 80, 'distance_penalty': 1.0, 'lat': 39.120, 'lon': 27.180},
        {'id': 402, 'priority': 3.5, 'hacim': 15, 'distance_penalty': 1.0, 'lat': 38.410, 'lon': 27.110},
        {'id': 403, 'priority': 3.6, 'hacim': 15, 'distance_penalty': 1.0, 'lat': 38.412, 'lon': 27.112},
        {'id': 404, 'priority': 3.4, 'hacim': 15, 'distance_penalty': 1.0, 'lat': 38.408, 'lon': 27.108},
        {'id': 405, 'priority': 3.7, 'hacim': 15, 'distance_penalty': 1.0, 'lat': 38.411, 'lon': 27.109},
        {'id': 406, 'priority': 3.5, 'hacim': 15, 'distance_penalty': 1.0, 'lat': 38.409, 'lon': 27.111},
        {'id': 407, 'priority': 3.8, 'hacim': 15, 'distance_penalty': 1.0, 'lat': 38.413, 'lon': 27.113},
    ]

def get_scenario_4_buyuk_olcekli_karmasa(node_count=60):
    nodes = []
    for i in range(node_count):
        lat = 38.0 + random.uniform(0, 1.2)
        lon = 26.5 + random.uniform(0, 1.5)
        nodes.append({
            'id': 500 + i,
            'priority': round(random.uniform(1.0, 10.0), 1),
            'hacim': random.randint(5, 40), 
            'distance_penalty': 1.0,
            'lat': round(lat, 4),
            'lon': round(lon, 4)
        })
    return nodes

def get_scenario_3_gercekci_tuzak():
    return [
        {'id': 501, 'priority': 5.0, 'hacim': 20, 'distance_penalty': 1.0, 'lat': 38.900, 'lon': 27.500},
        {'id': 502, 'priority': 3.0, 'hacim': 20, 'distance_penalty': 1.0, 'lat': 38.410, 'lon': 27.110},
        {'id': 503, 'priority': 3.0, 'hacim': 20, 'distance_penalty': 1.0, 'lat': 38.411, 'lon': 27.112},
        {'id': 504, 'priority': 3.0, 'hacim': 20, 'distance_penalty': 1.0, 'lat': 38.409, 'lon': 27.108},
        {'id': 505, 'priority': 3.0, 'hacim': 20, 'distance_penalty': 1.0, 'lat': 38.412, 'lon': 27.109},
        {'id': 506, 'priority': 3.0, 'hacim': 20, 'distance_penalty': 1.0, 'lat': 38.408, 'lon': 27.111},
    ]

def get_scenario_5_dev_kumeleme(node_count=500):
    centers = [
        {'lat': 38.462, 'lon': 27.217, 'base_p': 9.0},  
        {'lat': 38.384, 'lon': 27.177, 'base_p': 7.5},  
        {'lat': 38.459, 'lon': 27.112, 'base_p': 6.0},  
        {'lat': 38.390, 'lon': 27.045, 'base_p': 5.0},  
        {'lat': 38.490, 'lon': 27.060, 'base_p': 4.0},  
    ]
    nodes = []
    random.seed(42) 
    for i in range(node_count):
        center = random.choice(centers)
        lat = random.gauss(center['lat'], 0.5)
        lon = random.gauss(center['lon'], 0.5)
        priority = max(1.0, min(10.0, random.gauss(center['base_p'], 1.0)))
        nodes.append({
            'id': 1000 + i,
            'priority': round(priority, 1),
            'amount': random.randint(10, 30), 
            'distance_penalty': 1.0,
            'enlem': round(lat, 5),   
            'boylam': round(lon, 5)   
        })
    return nodes

def get_scenario_7_anti_greedy_akilli_tuzak(num_nodes_A=30, num_nodes_B=8):
    nodes = []
    random.seed(42)
    
    # Bölge A (Tuzak): Depoya çok yakın, çok sayıda ama düşük öncelikli
    for i in range(1, num_nodes_A + 1):
        nodes.append({
            'id': 6000 + i,
            'priority': round(random.uniform(1.0, 2.0), 1),
            'hacim': random.randint(5, 15),
            'distance_penalty': 1.0,
            'lat': round(random.uniform(38.405, 38.415), 5),
            'lon': round(random.uniform(27.115, 27.125), 5)
        })

    # Bölge B (Kritik): Depoya uzak, az sayıda ama çok yüksek öncelikli
    for i in range(1, num_nodes_B + 1):
        nodes.append({
            'id': 7000 + i,
            'priority': round(random.uniform(15.0, 25.0), 1),
            'hacim': random.randint(20, 30),
            'distance_penalty': 1.0,
            'lat': round(random.uniform(38.900, 39.000), 5),
            'lon': round(random.uniform(27.800, 27.900), 5)
        })
    return nodes

# Sanal Veritabanı Sınıfı (Testlerde gerçek VT'ye bağlanmamak için)
class DummyConn:
    def close(self): pass
    def cursor(self, *args, **kwargs): return self
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def execute(self, *args, **kwargs): pass
    def fetchall(self): return []
    def fetchone(self): return None

def inject_mock_data_to_models(mock_data, depot_id=19):
    state_matrix = []
    processed = []
    for d in mock_data:
        vol = d.get('hacim', d.get('amount', 0))
        lat_val = d.get('lat', d.get('enlem', 38.41))
        lon_val = d.get('lon', d.get('boylam', 27.12))
        
        features = [
            d['priority'] / 5.0, 1.0, vol / 100.0, 
            (lat_val - 38.41) / 0.1, (lon_val - 27.12) / 0.1, d['distance_penalty'] / 5.0 
        ]
        state_matrix.append(features)
        
        processed.append({
            'id': d['id'], 'depot_id': depot_id, 'priority': d['priority'],
            'amount': vol, 'hacim': vol, 'distance_penalty': d['distance_penalty'],
            'lat': lat_val, 'lon': lon_val, 'enlem': lat_val, 'boylam': lon_val, 'features': features
        })
        
    sm_array = np.array(state_matrix, dtype=np.float32)
    ppovepointe.GLOBAL_DATA[depot_id] = (sm_array, processed)
    
    # DB fonksiyonlarını eziyoruz ve args/kwargs alabilir hale getiriyoruz
    if hasattr(greedy, 'get_graph_vector_state'):
        greedy.get_graph_vector_state = lambda *args, **kwargs: processed
    if hasattr(ppo_For_Greedy, 'get_graph_vector_state'):
        ppo_For_Greedy.get_graph_vector_state = lambda *args, **kwargs: (sm_array, processed)
        
    # DB Bağlantılarını engelliyoruz (gerçek sorgu çalışmaması için)
    if hasattr(ppo_For_Greedy, 'get_db_connection'):
        ppo_For_Greedy.get_db_connection = lambda: DummyConn()
    if hasattr(greedy, 'get_db_connection'):
        greedy.get_db_connection = lambda: DummyConn()

    return processed

# ===============================
# ADAPTER FONKSİYONLARI
# ===============================
def run_greedy_adapter(depot_id, vehicle_capacity, num_trucks):
    # Dummy bağlantı gönderiyoruz (ezilmiş fonksiyona gidecek)
    raw_data = greedy.get_graph_vector_state(depot_id, DummyConn())
    fulfilled_ids = set()
    all_routes_flat = []
    toplam_mesafe = 0.0

    for truck_idx in range(num_trucks):
        available_data = [d for d in raw_data if d['id'] not in fulfilled_ids]
        if not available_data: break 

        res = greedy.dynamic_greedy_knapsack_selection(
            available_data, max_capacity=vehicle_capacity, start_lat=38.41, start_lon=27.12
        )
        truck_route = res.get('selected_items', [])
        if not truck_route: break

        last_lat, last_lon = 38.41, 27.12
        for item in truck_route:
            all_routes_flat.append({
                'talep_id': item['id'], 
                'alinan_miktar': item['hacim'],
                'truck_id': truck_idx + 1 
            })
            fulfilled_ids.add(item['id'])
            toplam_mesafe += haversine_distance(last_lat, last_lon, item['lat'], item['lon'])
            last_lat, last_lon = item['lat'], item['lon']

    return {"status": "success", "route": all_routes_flat, "total_distance": toplam_mesafe}

def run_hybrid_adapter(depot_id, vehicle_capacity, num_trucks):
    res = ppo_For_Greedy.generate_fleet_routes(depot_id, vehicle_capacity, num_trucks=num_trucks)
    if res.get("status") == "error": return res
        
    all_routes_flat = []
    toplam_mesafe = 0.0
    for truck in res.get('fleet_routes', []):
        last_lat, last_lon = 38.41, 27.12
        for durak in truck['route']:
            all_routes_flat.append({
                'talep_id': durak['talep_id'], 
                'alinan_miktar': durak.get('alinan_miktar', 0),
                'truck_id': truck['truck_id'],              
                'cluster': truck.get('target_cluster', '-') 
            })
            toplam_mesafe += haversine_distance(last_lat, last_lon, durak['enlem'], durak['boylam'])
            last_lat, last_lon = durak['enlem'], durak['boylam']
            
    return {"status": "success", "route": all_routes_flat, "total_distance": toplam_mesafe}

def run_pure_ppo_adapter(depot_id, vehicle_capacity, num_trucks):
    # Çevresel değişkeni (env) kontrol ediyoruz
    model_path = os.environ.get(
        'PPO_MODEL_PATH', 
        "C:\\Users\\ACER\\Desktop\\tırOptimizasyonu\\afet_lojistik_final_model.pth"
    )
    
    # AfetLojistikEnv DB bağlantısını da mock'luyoruz
    with patch('ppovepointe.get_db_connection', return_value=DummyConn()):
        env = AfetLojistikEnv(depot_id=depot_id, truck_max_capacity=vehicle_capacity)
        state, mask = env.reset()

    agent = PPOAgent(node_dim=NODE_DIM, hidden_dim=128)
    try:
        state_dict = torch.load(model_path, map_location="cpu")
    except Exception as e:
        return {"status": "error", "message": f"Model yüklenemedi: {e}"}
    
    if isinstance(state_dict, dict):
        agent.load_state_dict(state_dict)
    else:
        agent = state_dict
    
    agent.eval()
    done = False
    all_routes_flat = []
    toplam_mesafe = 0.0
    last_lat, last_lon = 38.41, 27.12

    while not done:
        try:
            if hasattr(agent, "predict"):
                state_np = state.numpy() if hasattr(state, "numpy") else state
                scores = agent.predict(state_np)
                scores_t = torch.tensor(scores, dtype=torch.float32)
                scores_t = scores_t.masked_fill(mask == 0, float('-inf'))
                if torch.isinf(scores_t).all(): break
                action = torch.argmax(scores_t).item()

            elif hasattr(agent, "forward") or callable(agent):
                state_t = state.unsqueeze(0) if isinstance(state, torch.Tensor) else torch.tensor(state).unsqueeze(0)
                mask_t = mask.unsqueeze(0) if isinstance(mask, torch.Tensor) else torch.tensor(mask).unsqueeze(0)
                probs, _ = agent(state_t, mask_t)
                valid_probs = probs.squeeze(0) * mask
                if valid_probs.sum() <= 0: break
                action = torch.argmax(valid_probs).item()
            else:
                return {"status": "error", "message": "Bilinmeyen model formatı."}

        except Exception as e:
            return {"status": "error", "message": f"Tahmin Hatası: {str(e)}"}

        talep = env.processed_data[action]
        state, mask, reward, done, delivered_ids = env.step(action)

        for tid in delivered_ids:
            teslim_edilen = next((t for t in env.processed_data if t['id'] == tid), None)
            if teslim_edilen:
                all_routes_flat.append({
                    'talep_id': tid, 
                    'alinan_miktar': teslim_edilen.get('amount', 0),
                    'truck_id': 1 
                })

        hedef_lat, hedef_lon = float(talep['enlem']), float(talep['boylam'])
        toplam_mesafe += haversine_distance(last_lat, last_lon, hedef_lat, hedef_lon)
        last_lat, last_lon = hedef_lat, hedef_lon

    return {"status": "success", "route": all_routes_flat, "total_distance": toplam_mesafe}

# ===============================
# DEĞERLENDİRME MOTORU
# ===============================
def evaluate_mock_scenario(scenario_name, raw_mock_data, depot_id=19, truck_capacity=100.0, num_trucks=2, print_details=False):
    print("\n" + "="*95)
    print(f"🔬 TEST SENARYOSU: {scenario_name}")
    print("="*95)
    
    processed_mock_data = inject_mock_data_to_models(raw_mock_data, depot_id)
    toplam_dugum = len(raw_mock_data)
    priority_map = {d['id']: d['priority'] for d in raw_mock_data}
    
    results = []
    detailed_routes = {} 
    
    models = {
        "Greedy Filo": run_greedy_adapter,
        "Hibrit Filo (KMeans+PPO)": run_hybrid_adapter,
        "Saf PPO": run_pure_ppo_adapter
    }

    for model_name, model_func in models.items():
        tracemalloc.start()
        start_time = time.time()
        
        try:
            res = model_func(depot_id=depot_id, vehicle_capacity=truck_capacity, num_trucks=num_trucks)
            if res.get("status") == "error": 
                raise ValueError(res.get("message", "Model hata döndürdü."))
        except Exception as e:
            import traceback
            tracemalloc.stop()
            print(f"\n❌ {model_name} MODELİ ÇÖKTÜ! HATA DETAYI: {e}")
            results.append({"Model": model_name, "Durum": "Çöktü/Hatalı"})
            continue

        exec_time = time.time() - start_time
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        route = res.get('route', [])
        detailed_routes[model_name] = route 
        
        selected_ids = [durak['talep_id'] for durak in route]
        
        gidilen_mesafe = res.get('total_distance', 0.0)
        oncelik_skoru = sum(priority_map.get(tid, 0) for tid in selected_ids)
        verim = oncelik_skoru / gidilen_mesafe if gidilen_mesafe > 0 else 0

        results.append({
            "Model": model_name,
            "Süre (sn)": round(exec_time, 4),
            "Bellek (MB)": round(peak_mem / (1024*1024), 2),
            "Mesafe (km)": round(gidilen_mesafe, 2),
            "Öncelik Skoru": round(oncelik_skoru, 2),
            "Verim (Puan/km)": round(verim, 3),
            "Kalan Talep": toplam_dugum - len(route)
        })

    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    
    if print_details:
        print("\n" + "="*95)
        print(f"📄 DETAYLI ROTA DÖKÜMÜ ({scenario_name})")
        print("="*95)
        
        for m_name, route_list in detailed_routes.items():
            print(f"\n[{m_name.upper()} ROTASI]")
            if not route_list:
                print("   Hiçbir rota oluşturulamadı.")
                continue
                
            for i, durak in enumerate(route_list):
                ext = ""
                if 'truck_id' in durak: ext += f" | Araç: #{durak['truck_id']}"
                if 'cluster' in durak: ext += f" | Küme: {durak['cluster']}"
                print(f"   {i+1}. Adım -> Talep ID: {durak['talep_id']} | Miktar: {durak.get('alinan_miktar', 0)}{ext}")


# ===============================
# ANA ÇALIŞTIRMA BLOĞU
# ===============================
if __name__ == "__main__":
    sys.stdout = PrintLogger("afet_lojistik_test_raporu.txt")
    
    print("===============================================================================================")
    print("AFET LOJİSTİK SİSTEMİ - KAPSAMLI TEST VE KIYASLAMA RAPORU (STANDALONE V2)")
    print("Tarih:", time.strftime("%Y-%m-%d %H:%M:%S"))
    print("===============================================================================================")

    # 1. Aşama: Analitik Senaryolar 
    num_test_trucks = 1
    evaluate_mock_scenario("SENARYO 1: DAĞINIK ACİLİYET", get_scenario_1_daginik_aciliyet(), num_trucks=num_test_trucks)
    evaluate_mock_scenario("SENARYO 2: KAPASİTE DARBOĞAZI", get_scenario_2_knapsack_darbogaz(), num_trucks=num_test_trucks)
    evaluate_mock_scenario("SENARYO 3: GREEDY TUZAĞI", get_scenario_3_greedy_tuzagi(), num_trucks=num_test_trucks)
    evaluate_mock_scenario("SENARYO 4: BÜYÜK ÖLÇEKLİ KARIŞIKLIK", get_scenario_4_buyuk_olcekli_karmasa(node_count=60), num_trucks=num_test_trucks)
    evaluate_mock_scenario("SENARYO 5: GERÇEKÇİ TUZAK", get_scenario_3_gercekci_tuzak(), num_trucks=num_test_trucks)
    
    # YENİ EKLENEN: SENARYO 7 (ANTI-GREEDY AKILLI TUZAK)
    anti_greedy_data = get_scenario_7_anti_greedy_akilli_tuzak(num_nodes_A=30, num_nodes_B=8)
    total_volume = sum(d['hacim'] for d in anti_greedy_data)
    darbogaz_kapasitesi = total_volume * 0.40  

    evaluate_mock_scenario(
        scenario_name=f"SENARYO 7: ANTİ-GREEDY AKILLI TUZAK (Dinamik Kapasite: {darbogaz_kapasitesi:.1f})", 
        raw_mock_data=anti_greedy_data, 
        truck_capacity=darbogaz_kapasitesi, 
        num_trucks=1,
        print_details=True 
    )
    
    # 2. Aşama: Dev Stres Testi
    evaluate_mock_scenario(
        scenario_name="SENARYO 8: BÜYÜK ÖLÇEKLİ KÜMELEME STRES TESTİ (500 DÜĞÜM)", 
        raw_mock_data=get_scenario_5_dev_kumeleme(500), 
        depot_id=999, 
        truck_capacity=100.0, 
        num_trucks=120, 
        print_details=False 
    )
    
    print("\n✅ TÜM TESTLER TAMAMLANDI. Çıktılar 'afet_lojistik_test_raporu.txt' dosyasına kaydedildi.")