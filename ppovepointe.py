import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
import sys
import threading
import random
import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime, timezone

# ===============================
# SABİTLER & BOYUTLAR
# ===============================
MAX_DEMAND        = float(os.environ.get('MAX_DEMAND', 200.0))
MAX_URGENCY       = float(os.environ.get('MAX_URGENCY', 5.0))
MAX_AGING         = float(os.environ.get('MAX_AGING', 10.0))

BASE_FEATURE_DIM  = 6   # get_graph_vector_state'ten gelen sütun sayısı
EXTRA_FEATURE_DIM = 3   # [kapasite_norm, lat, lon]
NODE_DIM          = BASE_FEATURE_DIM + EXTRA_FEATURE_DIM  # = 9

# ===============================
# GLOBAL VERİ DEPOSU (Thread-safe)
# ===============================
GLOBAL_DATA      = {}
GLOBAL_DATA_LOCK = threading.Lock()

# ===============================
# VERİ TABANI BAĞLANTISI
# ===============================
def get_db_connection():
    """Çevresel değişkenlerden veritabanı bağlantısı oluşturur."""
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
# VERİ HAZIRLIĞI
# ===============================
def get_graph_vector_state(depot_id, conn):
    """
    Verilen depot_id için bekleyen talepler üzerinden
    (state_matrix, processed_data) döndürür.
    Veri yoksa (boş array, boş liste) döner — asla None dönmez.
    """
    processed_data = []
    node_list      = []
    current_time   = datetime.now(timezone.utc)
    
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        # 1. Talepleri, Ürünleri ve Alanları JOIN ile çek
        query_talepler = """
            SELECT 
                i."ihtiyacID", i."ihtiyacmiktar", i."talepZamanı", i."urunID",
                u."Aciliyet", u."urunHacim",
                a."enlem", a."boylam"
            FROM "ihtiyac" i
            JOIN "urunler" u ON i."urunID" = u."urunID"
            JOIN "ToplanmaAlanları" a ON i."alanID" = a."alanID"
            WHERE i."ihtiyacdurum" = 'Beklemede' AND a."depoID" = %s
        """
        cur.execute(query_talepler, (depot_id,))
        talepler = cur.fetchall()

        for talep in talepler:
            # Aciliyet
            base_urgency = float(talep['Aciliyet'])
            urgency_norm = base_urgency / MAX_URGENCY

            # Bekleme Süresi (Talep zamanı timezone bilgisi yoksa UTC ekle)
            talep_zamani = talep['talepZamanı']
            if talep_zamani.tzinfo is None:
                talep_zamani = talep_zamani.replace(tzinfo=timezone.utc)

            wait_delta   = current_time - talep_zamani
            wait_hours   = max(0.0, wait_delta.total_seconds() / 3600)
            aging_factor = min((1.05 ** wait_hours), MAX_AGING) / MAX_AGING

            # Miktar
            ihtiyac_miktar = float(talep['ihtiyacmiktar'])

            # Mevcut depoda stok kontrolü
            cur.execute("""
                SELECT "urunMiktar" FROM "depo_urun"
                WHERE "depoID" = %s AND "urunID" = %s
            """, (depot_id, talep['urunID']))
            stok_kaydi = cur.fetchone()

            if not stok_kaydi or float(stok_kaydi['urunMiktar']) < ihtiyac_miktar:
                # Alternatif stok kontrolü (Kendi deposu hariç)
                cur.execute("""
                    SELECT 1 FROM "depo_urun"
                    WHERE "urunID" = %s AND "urunMiktar" >= %s AND "depoID" != %s
                    LIMIT 1
                """, (talep['urunID'], ihtiyac_miktar, depot_id))
                alternatif_stok = cur.fetchone()
                
                distance_penalty = 2.5 if alternatif_stok else 5.0
            else:
                distance_penalty = 1.0

            # Hacim ve Miktar Normalizasyonu
            amount      = float(ihtiyac_miktar * float(talep['urunHacim']))
            amount_norm = amount / MAX_DEMAND

            # Koordinat ve Normalizasyonlar
            lat      = float(talep['enlem'])
            lon      = float(talep['boylam'])
            lat_norm = (lat - 38.41) / 0.1
            lon_norm = (lon - 27.12) / 0.1

            distance_penalty_norm = distance_penalty / 5.0

            node_features = [
                urgency_norm,
                aging_factor,
                amount_norm,
                lat_norm,
                lon_norm,
                distance_penalty_norm,
            ]

            # Boyut garantisi: BASE_FEATURE_DIM kadar olmalı
            assert len(node_features) == BASE_FEATURE_DIM, (
                f"node_features boyutu {len(node_features)}, beklenen {BASE_FEATURE_DIM}"
            )

            node_list.append(node_features)

            processed_data.append({
                'id'              : talep['ihtiyacID'],
                'depot_id'        : depot_id,
                'priority'        : urgency_norm * aging_factor,
                'distance_penalty': distance_penalty,
                'amount'          : amount,
                'enlem'           : lat,
                'boylam'          : lon,
            })

    if node_list:
        state_matrix = np.array(node_list, dtype=np.float32)
    else:
        state_matrix = np.empty((0, BASE_FEATURE_DIM), dtype=np.float32)

    return state_matrix, processed_data

# ===============================
# VERİ ÖN YÜKLEME (tek mekanizma)
# ===============================
def preload_all_depots(depots):
    """
    Verilen depot listesini veritabanından çekip GLOBAL_DATA'ya yazar.
    Thread-safe. DB bağlantılarını işin sonunda kapatır.
    """
    global GLOBAL_DATA

    conn = get_db_connection()
    try:
        for d_id in depots:
            print(f"📦 Veritabanından veri ön-yüklemesi: Depo {d_id}")
            state, processed = get_graph_vector_state(d_id, conn)

            if len(processed) == 0:
                print(f"⚠️ Uyarı: Depo {d_id} için bekleyen talep bulunamadı, atlanıyor.")
                continue

            with GLOBAL_DATA_LOCK:
                GLOBAL_DATA[d_id] = (state, processed)
    finally:
        conn.close()
        print("🔌 DB bağlantısı güvenli şekilde kapatıldı.")
# ===============================
# ENCODER
# ===============================
class Encoder(nn.Module):
    def __init__(self, input_dim=NODE_DIM, hidden_dim=128, nhead=8, num_layers=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding  = nn.Linear(input_dim, hidden_dim)
 
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm        = nn.LayerNorm(hidden_dim)
 
    def forward(self, x, mask=None):
        x = self.embedding(x)
 
        if mask is not None:
            key_padding_mask = (mask == 0)
            encoded_nodes    = self.transformer(x, src_key_padding_mask=key_padding_mask)
        else:
            encoded_nodes = self.transformer(x)
 
        encoded_nodes = self.norm(encoded_nodes)
 
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).expand_as(encoded_nodes)
            denom         = mask.sum(dim=1, keepdim=True).clamp(min=1)
            context       = (encoded_nodes * mask_expanded).sum(dim=1) / denom
        else:
            context = encoded_nodes.mean(dim=1)
 
        return encoded_nodes, context
 
 
# ===============================
# POINTER ATTENTION
# ===============================
class PointerAttention(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.W_query    = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_ref      = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v          = nn.Parameter(torch.empty(hidden_dim))
        nn.init.uniform_(self.v, -1 / math.sqrt(hidden_dim), 1 / math.sqrt(hidden_dim))
 
    def forward(self, decoder_hidden, encoded_nodes, mask=None):
        query  = self.W_query(decoder_hidden).unsqueeze(1)  # (B, 1, H)
        ref    = self.W_ref(encoded_nodes)                  # (B, N, H)
        energy = torch.tanh(query + ref)                    # (B, N, H)
        score  = torch.sum(self.v * energy, dim=-1)         # (B, N)
 
        if mask is not None:
            score = score.masked_fill(mask == 0, -1e9)
 
        score = score - score.max(dim=-1, keepdim=True)[0]
        probs = F.softmax(score, dim=-1)
 
        # NaN koruması: tüm maske sıfırsa uniform dağılıma düş
        if mask is not None and mask.sum(dim=-1).min() == 0:
            probs = torch.where(
                torch.isnan(probs),
                torch.ones_like(probs) * 1e-7,
                probs,
            )
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
 
        return probs
 
 
# ===============================
# PPO AGENT
# ===============================
class PPOAgent(nn.Module):
    def __init__(self, node_dim=NODE_DIM, hidden_dim=128):
        super().__init__()
        self.encoder     = Encoder(node_dim, hidden_dim)
        self.pointer     = PointerAttention(hidden_dim)
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
 
    def forward(self, nodes, mask):
        encoded_nodes, context = self.encoder(nodes, mask)
        probs       = self.pointer(context, encoded_nodes, mask)
        state_value = self.critic_head(context)
        return probs, state_value
 
    def act(self, nodes, mask):
        probs, state_value = self.forward(nodes, mask)
        dist   = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), state_value
 
 
# ===============================
# PPO GÜNCELLEME
# ===============================
def update_ppo(agent, optimizer, states, masks, actions,
               old_log_probs, returns, advantages):
    new_probs, state_values = agent(states, masks)
    dist          = torch.distributions.Categorical(new_probs)
    new_log_probs = dist.log_prob(actions)
    entropy       = dist.entropy().mean()
 
    ratio = torch.exp(new_log_probs - old_log_probs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 0.8, 1.2) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()
 
    value_loss = F.mse_loss(state_values.squeeze(), returns)
    loss       = policy_loss + 0.5 * value_loss - 0.01 * entropy
 
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.parameters(), max_norm=1.0)
    optimizer.step()
 
 
# ===============================
# YARDIMCI
# ===============================
def haversine_distance(lat1, lon1, lat2, lon2):
    R       = 6371.0
    phi1    = math.radians(lat1)
    phi2    = math.radians(lat2)
    dphi    = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
 
 
# ===============================
# ORTAM
# ===============================
class AfetLojistikEnv:
    # Reward ölçeği ile uyumlu mesafe cezası katsayısı
    DISTANCE_SCALE = 0.05   # km başına düşen ceza ağırlığı
 
    def __init__(self, depot_id, truck_max_capacity=100):
        self.depot_id         = depot_id
        self.max_capacity     = truck_max_capacity
        self.current_capacity = truck_max_capacity
        self.depot_lat        = 38.41
        self.depot_lon        = 27.12
        self.last_lat         = self.depot_lat
        self.last_lon         = self.depot_lon
        self.mask             = None
        self._base_state      = None   # (N, BASE_FEATURE_DIM) — hiç değişmez
        self.state_data       = None   # (N, NODE_DIM)         — her step güncellenir
        self.processed_data   = None
 
    # --------------------------------------------------
    def reset(self):
        with GLOBAL_DATA_LOCK:
            if self.depot_id not in GLOBAL_DATA:
                raise ValueError(f"Depo {self.depot_id} verisi önceden yüklenmemiş!")
            state_matrix_orig, processed_info_orig = GLOBAL_DATA[self.depot_id]
 
        # Base özellikleri ayrı sakla — step'te asla dokunulmaz
        self._base_state    = np.copy(state_matrix_orig)
        self.processed_data = [item.copy() for item in processed_info_orig]
 
        num_nodes             = self._base_state.shape[0]
        self.last_lat         = self.depot_lat
        self.last_lon         = self.depot_lon
        self.current_capacity = self.max_capacity
        self.mask             = torch.ones(num_nodes, dtype=torch.float32)
 
        # Boyut garantisi
        assert self._base_state.shape[1] == BASE_FEATURE_DIM, (
            f"_base_state sütun sayısı {self._base_state.shape[1]}, "
            f"beklenen {BASE_FEATURE_DIM}"
        )
 
        self.state_data = self._build_state()   # (N, NODE_DIM)
        return torch.FloatTensor(self.state_data), self.get_combined_mask()
 
    # --------------------------------------------------
    def _build_state(self):
        """
        Her zaman _base_state (N, BASE_FEATURE_DIM) üzerine
        extra (N, EXTRA_FEATURE_DIM) ekler → (N, NODE_DIM).
        """
        num_nodes      = self._base_state.shape[0]
        cap_norm       = self.current_capacity / self.max_capacity
        extra_features = np.array(
            [[cap_norm, self.last_lat, self.last_lon] for _ in range(num_nodes)],
            dtype=np.float32,
        )
        state = np.concatenate([self._base_state, extra_features], axis=1)
        assert state.shape[1] == NODE_DIM, (
            f"_build_state boyutu {state.shape[1]}, beklenen {NODE_DIM}"
        )
        return state
 
    # --------------------------------------------------
    def get_combined_mask(self):
        combined_mask = self.mask.clone()
        for i, talep in enumerate(self.processed_data):
            if self.mask[i] == 0 or talep['amount'] > self.current_capacity:
                combined_mask[i] = 0
        return combined_mask
 
    # --------------------------------------------------
    def step(self, action_idx):
        main_talep = self.processed_data[action_idx]
        target_lat = float(main_talep['enlem'])
        target_lon = float(main_talep['boylam'])
 
        distance = haversine_distance(
            self.last_lat, self.last_lon, target_lat, target_lon
        )
 
        step_reward     = 0.0
        processed_count = 0
        delivered_ids   = []
 
        for i, talep in enumerate(self.processed_data):
            if self.mask[i] == 1:
                same_loc = (
                    abs(float(talep['enlem']) - target_lat) < 0.0001 and
                    abs(float(talep['boylam']) - target_lon) < 0.0001
                )
                if same_loc and talep['amount'] <= self.current_capacity:
                    self.current_capacity -= talep['amount']
                    self.mask[i] = 0
                    delivered_ids.append(talep['id'])
                    # FIX: parantez eklendi, yorum güncellendi
                    # priority ∈ [0,1] → **4 * 20 → max 20.0
                    talep_reward = (talep['priority'] ** 4 * 20) / talep['distance_penalty']
                    step_reward += talep_reward
                    processed_count += 1
 
        # FIX: ölçeklendirilmiş mesafe cezası (lineer, reward ile dengeli)
        distance_penalty = -self.DISTANCE_SCALE * distance*10
 
        if processed_count > 1:
            distance_penalty += 10
            print(f"⚡ AYNI ALANDA {processed_count} İHTİYAÇ BİRDEN KARŞILANDI!")
 
        final_reward = step_reward + distance_penalty
 
        self.last_lat, self.last_lon = target_lat, target_lon
 
        # _base_state'ten yeniden inşa et → boyut her zaman (N, NODE_DIM)
        self.state_data = self._build_state()
        new_mask        = self.get_combined_mask()
        done            = (new_mask.sum() == 0)
 
        if done:
            safe_capacity = max(0.0, self.current_capacity)
            if safe_capacity == 0:
                final_reward += 15.0
            else:
                final_reward -= (safe_capacity / self.max_capacity) * 5.0
 
        return torch.FloatTensor(self.state_data), new_mask, final_reward, done,delivered_ids
 
 
# ===============================
# EĞİTİM
# ===============================
def train():
    depots = [20]
    preload_all_depots(depots)
 
    with GLOBAL_DATA_LOCK:
        active_depots = list(GLOBAL_DATA.keys())
 
    if not active_depots:
        print("❌ Eğitilecek veri bulunamadı.")
        return
 
    agent     = PPOAgent(node_dim=NODE_DIM, hidden_dim=128)
    optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4)
    epochs    = 100
 
    print(f"🚀 Eğitim Başlıyor | Aktif Depolar: {active_depots} | Epoch: {epochs}")
    all_delivered_ids = []
    for epoch in range(epochs):
        selected_depot = random.choice(active_depots)
        env = AfetLojistikEnv(depot_id=selected_depot)
 
        states, masks, actions = [], [], []
        log_probs, rewards, values, dones = [], [], [], []
 
        state, mask    = env.reset()
        expected_shape = state.shape
        print(f"[DEBUG] Epoch {epoch+1} | Depo: {selected_depot} | State shape: {state.shape} | Mask sum: {mask.sum()}")
        talep_sayisi   = len(env.processed_data)
        T_horizon      = max(256, talep_sayisi * 2)
        epoch_total_reward = 0.0
 
        t = 0
        while t < T_horizon:
            # Maske boşsa episode bitti — yeni episode başlat
            if mask.sum() == 0:
                state, mask = env.reset()
                # Boyut tutarsızlığı varsa epoch'u bitir
                if state.shape != expected_shape:
                    break
                # reset sonrası hâlâ maske boşsa (veri yok) çık
                if mask.sum() == 0:
                    break
 
            action, log_prob, _, val = agent.act(
                state.unsqueeze(0), mask.unsqueeze(0)
            )
 
            next_state, next_mask, reward, done, step_delivered_ids = env.step(action.item())
 
            states.append(state)
            masks.append(mask)
            actions.append(action)
            log_probs.append(log_prob)
            rewards.append(reward)
            values.append(val)
            dones.append(done)
            all_delivered_ids.extend(step_delivered_ids)
 
            epoch_total_reward += reward
            state = next_state
            mask  = next_mask
            t    += 1
 
            # done sonrası sadece state/mask güncellendi;
            # döngünün başı reset'i halleder — çifte reset yok
            if done:
                state, mask = env.reset()
                if state.shape != expected_shape:
                    break
                if mask.sum() == 0:
                    break
 
        if len(states) < 2:
            print(f"⚠️ Epoch {epoch+1}: Yeterli adım toplanamadı, atlanıyor.")
            continue
 
        s_vec  = torch.stack(states)
        m_vec  = torch.stack(masks)
        a_vec  = torch.stack(actions)
        lp_vec = torch.stack(log_probs).detach()
        v_vec  = torch.stack(values).detach()
 
        # Discounted returns
        returns        = []
        discounted_sum = 0.0
        for r, d in zip(reversed(rewards), reversed(dones)):
            if d:
                discounted_sum = 0.0
            discounted_sum = r + 0.99 * discounted_sum
            returns.insert(0, discounted_sum)
 
        returns    = torch.tensor(returns, dtype=torch.float32)
        advantages = returns - v_vec.squeeze()
 
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
 
        update_ppo(agent, optimizer, s_vec, m_vec, a_vec, lp_vec, returns, advantages)
 
        avg_reward = epoch_total_reward / max(len(states), 1)
        print(
            f"📊 Epoch {epoch+1}/{epochs} "
            f"| Depo: {selected_depot} "
            f"| Ort. Ödül: {avg_reward:.4f} "
            f"| Adım: {len(states)}"
        )
 
        if (epoch + 1) % 10 == 0:
            ckpt_path = f"afet_lojistik_epoch_{epoch+1}.pth"
            torch.save(agent.state_dict(), ckpt_path)
            print(f"💾 Kontrol noktası kaydedildi: {ckpt_path}")
 
    # YENİ EKLENEN KISIM: Kodun çalıştığı klasörün tam yolunu bul
    current_dir = os.path.dirname(os.path.abspath(__file__))
    final_model_path = os.path.join(current_dir, "afet_lojistik_final_model.pth")
    
    print(f"⏳ Model kaydediliyor... Hedef klasör: {final_model_path}")
    
    try:
        # Modeli tam yola kaydet
        torch.save(agent.state_dict(), final_model_path)
        print(f"✅ Eğitim tamamlandı → Model başarıyla kaydedildi: {final_model_path}")
    except Exception as e:
        print(f"❌ Model kaydedilirken bir hata oluştu: {e}")
import time
if __name__ == "__main__":
    start_time = time.time()
    train()
    end_time = time.time()
    print(f" {end_time - start_time:.2f} saniye sürdü.")
