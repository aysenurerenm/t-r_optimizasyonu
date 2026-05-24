import os
import sys
import math
import numpy as np
import pandas as pd
import torch
import psycopg2
from sklearn.cluster import KMeans
from kneed import KneeLocator

# ===============================
# EĞİTİM DOSYASINDAN İÇERİ AKTARMA
# ===============================
from ppovepointe import PPOAgent, get_graph_vector_state, NODE_DIM

# ===============================
# INFERENCE ÖZEL SABİTLERİ (ENV ÜZERİNDEN)
# ===============================
CLUSTER_THRESHOLD = int(os.environ.get('CLUSTER_THRESHOLD', 30))
MAX_K_LIMIT       = int(os.environ.get('MAX_K_LIMIT', 15))
MAX_PPO_NODES     = int(os.environ.get('MAX_PPO_NODES', 100))
DEPO_LAT          = float(os.environ.get('DEPO_LAT', 38.41))
DEPO_LON          = float(os.environ.get('DEPO_LON', 27.12))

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
        sys.exit(1)

# ===============================
# YARDIMCI FONKSİYONLAR
# ===============================
def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = math.sin(math.radians(lat2 - lat1) / 2) ** 2 + \
        math.cos(phi1) * math.cos(phi2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

# ===============================
# KÜMELEME (OPTİMİZE + ÖNCELİK DAHİL)
# ===============================
def apply_conditional_kmeans(processed_data):
    df = pd.DataFrame(processed_data)

    if len(df) <= CLUSTER_THRESHOLD or len(df) == 3:
        df['kume_id'] = 0
        for item in processed_data:
            item['kume_id'] = 0
        return df

    # ✅ Önceliği de kümelemeye dahil et (coğrafya baskın, öncelik destekleyici)
    priority_max = df['priority'].max()
    priority_weight = 0.3

    coords = df[['enlem', 'boylam']].values
    priority_col = (df['priority'].values / max(priority_max, 1e-9)).reshape(-1, 1) * priority_weight
    X = np.hstack([coords, priority_col])

    num_unique_coords = len(df[['enlem', 'boylam']].drop_duplicates())
    max_k = min(MAX_K_LIMIT, num_unique_coords)
    if max_k < 2: max_k = 2

    inertias = []
    K_range = range(1, max_k + 1)
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto').fit(X)
        inertias.append(kmeans.inertia_)

    try:
        kl = KneeLocator(K_range, inertias, curve="convex", direction="decreasing")
        optimal_k = kl.elbow if kl.elbow else max(3, max_k // 2)
    except:
        optimal_k = max(3, max_k // 2)

    optimal_k = min(optimal_k, max_k)

    final_kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init='auto')
    labels = final_kmeans.fit_predict(X)
    df['kume_id'] = labels

    for i, item in enumerate(processed_data):
        item['kume_id'] = int(labels[i])

    return df

# ===============================
# GREEDY SEÇİMİ (OPTİMİZE EDİLMİŞ SKOR)
# ===============================
def dynamic_greedy_selection(cluster_data, max_capacity, start_lat, start_lon):
    remaining_capacity = max_capacity
    selected_items = []
    current_lat, current_lon = start_lat, start_lon
    unselected = list(cluster_data)

    while unselected and remaining_capacity > 0 and len(selected_items) < MAX_PPO_NODES:
        best_item, best_score = None, -1

        for item in unselected:
            if item['amount'] <= remaining_capacity:
                dist = haversine_distance(current_lat, current_lon, item['enlem'], item['boylam'])
                
                # ✅ priority**3: yüksek öncelikli talepler çok daha güçlü öne çıkar
                # ✅ amount**0.5: büyük yükler hafifçe engellenir ama bloke olmaz
                # ✅ dist**0.5: mesafe etkisi yumuşatıldı, uzak yüksek öncelikli talepler kaybolmaz
                score = (item['priority'] ** 1.5) / (item['amount'] * item['distance_penalty'] * (dist + 1))

                if score > best_score:
                    best_score = score
                    best_item = item

        if not best_item:
            break

        selected_items.append(best_item)
        remaining_capacity -= best_item['amount']
        current_lat, current_lon = best_item['enlem'], best_item['boylam']
        unselected.remove(best_item)

    return selected_items

# ===============================
# HIZLI INFERENCE ORTAMI
# ===============================
class FastInferenceEnv:
    def __init__(self, selected_data, truck_capacity):
        self.max_capacity = truck_capacity
        self.current_capacity = truck_capacity
        self.last_lat = DEPO_LAT
        self.last_lon = DEPO_LON

        self.processed_data = selected_data
        num_nodes = len(self.processed_data)
        self.mask = torch.ones(num_nodes, dtype=torch.float32)

        self._base_state = np.array([item['features'] for item in self.processed_data], dtype=np.float32)

    def get_state_and_mask(self):
        num_nodes = self._base_state.shape[0]
        cap_norm  = self.current_capacity / self.max_capacity

        extra = np.array([[cap_norm, self.last_lat, self.last_lon] for _ in range(num_nodes)], dtype=np.float32)
        state_data = np.concatenate([self._base_state, extra], axis=1)

        for i, talep in enumerate(self.processed_data):
            if self.mask[i] == 1 and talep['amount'] > self.current_capacity:
                self.mask[i] = 0

        return torch.FloatTensor(state_data), self.mask.clone()

    def step(self, action_idx):
        talep = self.processed_data[action_idx]

        self.current_capacity -= talep['amount']
        self.mask[action_idx] = 0
        self.last_lat = float(talep['enlem'])
        self.last_lon = float(talep['boylam'])

        done = (self.mask.sum() == 0)
        return done, talep

# ===============================
# YARDIMCI: ROTA SKORU HESAPLA
# ===============================
def rota_oncelik_skoru(rota, raw_data):
    id_to_priority = {d['id']: d['priority'] for d in raw_data}
    return sum(id_to_priority.get(d['talep_id'], 0) for d in rota)

# ===============================
# 🚀 PPO MODELİ İLE FİLO ROTA OLUŞTURMA (DİNAMİK YÖNLENDİRMELİ)
# ===============================
def generate_fleet_routes(depot_id, vehicle_capacity, num_trucks=100, model_path=None):

    # Model yolunu parametre gelmezse çevresel değişkenden al, yoksa varsayılanı kullan
    if model_path is None:
        model_path = os.environ.get(
            'PPO_MODEL_PATH', 
            "C:\\Users\\ACER\\Desktop\\tırOptimizasyonu\\afet_lojistik_final_model.pth"
        )

    # ✅ Agent oluştur ve modeli yükle
    agent = PPOAgent(node_dim=NODE_DIM, hidden_dim=128)

    if not os.path.exists(model_path):
        return {"status": "error", "message": f"Model dosyası bulunamadı: {model_path}"}

    state_dict = torch.load(model_path, map_location="cpu")
    if isinstance(state_dict, dict):
        agent.load_state_dict(state_dict)
    else:
        agent = state_dict

    agent.eval()

    # ✅ Veritabanı bağlantısı aç ve veriyi al
    conn = get_db_connection()
    try:
        state_matrix, raw_data = get_graph_vector_state(depot_id, conn)
    finally:
        conn.close()

    if not raw_data:
        return {"status": "error", "message": "Bu depo için bekleyen talep yok.", "fleet_routes": []}

    for i, data in enumerate(raw_data):
        data['features'] = state_matrix[i]

    # Başlangıç Kümelemesi (Kümelerin coğrafi sınırları statik kalır)
    apply_conditional_kmeans(raw_data)

    fleet_routes = []
    fulfilled_ids = set()
    truck_count = 0

    # ===============================
    # 🌍 GLOBAL DISPATCHER (DİNAMİK DÖNGÜ)
    # ===============================
    while truck_count < num_trucks and len(fulfilled_ids) < len(raw_data):
        
        # 1. Bekleyen (aktif) talepleri filtrele
        active_requests = [d for d in raw_data if d['id'] not in fulfilled_ids]
        if not active_requests:
            break

        # 2. Dinamik Aciliyet Skoru Hesaplama (Her araç için yeniden hesaplanır)
        df_active = pd.DataFrame(active_requests)
        
        cluster_sum  = df_active.groupby('kume_id')['priority'].sum()
        cluster_mean = df_active.groupby('kume_id')['priority'].mean()
        
        cluster_urgency = (cluster_sum * 0.6 + cluster_mean * 0.4).sort_values(ascending=False)
        target_cluster = cluster_urgency.index[0]
        cluster_data = [d for d in active_requests if d['kume_id'] == target_cluster]

        # 3. Kümeye Araç Ataması ve Yük Seçimi
        selected_items = dynamic_greedy_selection(
            cluster_data, max_capacity=vehicle_capacity,
            start_lat=DEPO_LAT, start_lon=DEPO_LON
        )

        if not selected_items:
            break

        # --- PPO ROTASI (Yerel Optimizasyon) ---
        env = FastInferenceEnv(selected_items, vehicle_capacity)
        ppo_route = []
        done = False

        while not done:
            state, mask = env.get_state_and_mask()
            if mask.sum() == 0:
                break
            with torch.no_grad():
                probs, _ = agent(state.unsqueeze(0), mask.unsqueeze(0))
                action = torch.argmax(probs, dim=-1).item()
            done, visited_node = env.step(action)
            ppo_route.append({
                "talep_id": visited_node['id'],
                "enlem": visited_node['enlem'],
                "boylam": visited_node['boylam'],
                "alinan_miktar": visited_node['amount']
            })

        # --- GREEDY ROTASI (Karşılaştırma için) ---
        greedy_items = dynamic_greedy_selection(
            selected_items, max_capacity=vehicle_capacity,
            start_lat=DEPO_LAT, start_lon=DEPO_LON
        )
        greedy_route = [{
            "talep_id": item['id'],
            "enlem": item['enlem'],
            "boylam": item['boylam'],
            "alinan_miktar": item['amount']
        } for item in greedy_items]

        # ✅ PPO vs Greedy Karşılaştırması
        ppo_skor    = rota_oncelik_skoru(ppo_route, raw_data)
        greedy_skor = rota_oncelik_skoru(greedy_route, raw_data)
        route = ppo_route if ppo_skor >= greedy_skor else greedy_route

        # 4. Durum Güncellemesi
        for durak in route:
            fulfilled_ids.add(durak['talep_id'])

        truck_count += 1
        fleet_routes.append({
            "truck_id": truck_count,
            "target_cluster": target_cluster,
            "route_count": len(route),
            "kazanan": "PPO" if ppo_skor >= greedy_skor else "Greedy",
            "route": route
        })

    return {
        "status": "success",
        "total_trucks_used": len(fleet_routes),
        "fleet_routes": fleet_routes
    }

if __name__ == "__main__":
    # Test ortamı değişkenleri (env'den alır, yoksa default kullanır)
    TARGET_DEPOT_ID = int(os.environ.get('TARGET_DEPOT_ID', 19))
    TRUCK_CAPACITY  = float(os.environ.get('TRUCK_CAPACITY', 100.0))
    NUM_TRUCKS      = int(os.environ.get('NUM_TRUCKS', 100))

    sonuc = generate_fleet_routes(
        depot_id=TARGET_DEPOT_ID, 
        vehicle_capacity=TRUCK_CAPACITY, 
        num_trucks=NUM_TRUCKS
    )
    
    print("\n📍 FİLO (MULTI-AGENT) ROTALARI:")
    for truck in sonuc.get('fleet_routes', []):
        print(f"\n🚛 ARAÇ #{truck['truck_id']} "
              f"(Küme: {truck['target_cluster']} | "
              f"Görev: {truck['route_count']} | "
              f"Kazanan: {truck.get('kazanan', '?')})")
        for i, durak in enumerate(truck['route']):
            print(f"   {i+1}. Durak -> Talep ID: {durak['talep_id']} | Miktar: {durak['alinan_miktar']:.2f}")