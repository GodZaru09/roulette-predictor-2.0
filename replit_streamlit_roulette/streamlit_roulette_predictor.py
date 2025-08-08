"""
Streamlit Roulette Predictor — Full Hybrid Prototype (Statistica + Video + Fisica + Auto-Calibrazione)

File: streamlit_roulette_predictor.py

Requirements (minimo):
    pip install streamlit numpy pandas scipy

Opzionali (fortemente consigliati per i moduli video/fisica):
    pip install opencv-python
    pip install numba   # opzionale, velocizza alcune funzioni

Esecuzione:
    streamlit run streamlit_roulette_predictor.py

Cosa include ora:
 - **Statistica storica**: frequenze decadute nel tempo, transizioni di Markov 1°, prossimità sulla ruota
 - **Modulo fisico avanzato (semplificato)**: Monte Carlo con attrito e rimbalzi stocastici
 - **Pipeline video avanzata (best-effort)**: tracking pallina con HoughCircles/threshold + Kalman, stima rotazione ruota con trasformazione polare, estrazione parametri cinematici
 - **Auto-calibrazione**: apprende nel tempo (sessione) i parametri medi del tavolo (ω ruota, ω pallina, attrito, angolo di rilascio)
 - **Fusione ibrida**: combina statistica e fisica (con o senza video) in un’unica distribuzione con pesi dinamici basati su affidabilità

Note: il codice punta alla robustezza e alla modularità, evitando dipendenze non essenziali. Se OpenCV non è disponibile, i moduli video restano disattivi e l’app continua a funzionare.
"""

import streamlit as st
import numpy as np
import pandas as pd
from math import ceil

# --- Tentativi import opzionali
try:
    import cv2
    OPENCV_AVAILABLE = True
except Exception:
    OPENCV_AVAILABLE = False

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False

# --- Costanti base
NUMBERS = list(range(37))  # 0..36
RED_NUMBERS = {1,3,5,7,9,12,14,16,18,19,21,23,25,27,30,32,34,36}
BLACK_NUMBERS = set(NUMBERS) - RED_NUMBERS - {0}
WHEEL_ORDER = [
    0,32,15,19,4,21,2,25,17,34,6,27,13,36,11,30,8,23,10,5,24,16,33,1,20,14,31,9,22,18,29,7,28,12,35,3,26
]
WHEEL_INDEX = {n:i for i,n in enumerate(WHEEL_ORDER)}

# --- Config pagina
st.set_page_config(page_title="Roulette Predictor — Hybrid", layout="wide")
st.title("Roulette Predictor — Prototipo Ibrido Completo")

# --- Sidebar: configurazioni
with st.sidebar:
    st.header("Parametri statistici")
    confidence = st.number_input("Confidenza (%)", 80, 99, 95)
    margin_error = st.number_input("Margine d'errore E", 0.01, 0.2, 0.05, step=0.01)
    decay_half_life = st.number_input("Mezza-vita (giri)", 1, 500, 50)

    st.header("Selezione numeri")
    risk_mode = st.selectbox("Metodo", ["Cumulativa (soglia)", "Top-N"], index=0)
    cum_prob_threshold = st.slider("Soglia cumulativa", 0.01, 0.9, 0.2, 0.01)
    top_n = st.slider("Top-N", 1, 12, 5)

    st.header("Moduli avanzati")
    enable_video = st.checkbox("Abilita input video (OpenCV)", value=False)
    enable_physical = st.checkbox("Abilita modello fisico", value=False)
    enable_autocal = st.checkbox("Abilita auto-calibrazione", value=False)

    st.caption("Se OpenCV non è presente, il modulo video sarà disattivato.")

# --- Input: ultimi numeri
st.subheader("Tabella: ultimi numeri usciti")
st.write("Inserisci gli ultimi numeri (prima colonna = più recente). L'IA calcola quanti servono per affidabilità.")
if 'history_df' not in st.session_state:
    st.session_state.history_df = pd.DataFrame({'last_numbers': []})

try:
    edited = st.experimental_data_editor(st.session_state.history_df, num_rows="dynamic")
except Exception:
    txt = st.text_area("Numeri separati da virgola (più recente a sinistra)")
    if txt.strip():
        vals = [x.strip() for x in txt.split(',') if x.strip()]
        edited = pd.DataFrame({'last_numbers': vals})
    else:
        edited = pd.DataFrame({'last_numbers': []})

def parse_history(df):
    nums = []
    for v in df['last_numbers'].tolist():
        try:
            if pd.isna(v):
                continue
            n = int(v)
            if 0 <= n <= 36:
                nums.append(n)
        except Exception:
            continue
    return nums

history = parse_history(edited)
st.write(f"Numeri validi inseriti: {len(history)}")

# --- Campionamento minimo
from math import ceil

def required_sample_size(confidence_pct: int, margin: float, p_hat: float = 0.5):
    z = {80:1.2816,85:1.4395,90:1.6449,95:1.96,99:2.5758}.get(int(confidence_pct),1.96)
    E = margin
    p = p_hat
    n = (z**2 * p * (1-p)) / (E**2)
    return int(ceil(n))

min_required = required_sample_size(confidence, margin_error)
st.info(f"Campionamento minimo consigliato (conf. {confidence}%, E={margin_error}): {min_required} giri")
if len(history) < min_required:
    st.warning(f"Storico {len(history)} < {min_required}. Analisi meno affidabile.")
else:
    st.success("Storico sufficiente per analisi più robusta.")

# --- Modelli statistici
import numpy as np

def empirical_probabilities(history_list, half_life):
    n = len(history_list)
    if n == 0:
        return np.ones(37)/37.0
    lam = np.log(2) / max(1, half_life)
    weights = np.array([np.exp(-lam*i) for i in range(n)])
    weights /= weights.sum()
    counts = np.zeros(37)
    for idx, val in enumerate(history_list):
        counts[val] += weights[idx]
    probs = counts / counts.sum()
    return probs


def markov_transition_prob(history_list):
    if len(history_list) < 2:
        return np.ones(37)/37.0
    transitions = np.zeros((37,37))
    for a,b in zip(history_list[:-1], history_list[1:]):
        transitions[a,b] += 1
    transitions += 1e-6
    transitions = transitions / transitions.sum(axis=1, keepdims=True)
    last = history_list[0]
    return transitions[last]


def wheel_proximity_score(history_list, half_life):
    scores = np.zeros(37)
    if len(history_list) == 0:
        return np.ones(37)/37.0
    for pos, val in enumerate(history_list):
        weight = np.exp(- (pos / max(1, half_life)))
        idx = WHEEL_INDEX[val]
        for d in range(0,4):
            for sign in (-1,1):
                neigh_idx = (idx + sign*d) % 37
                neigh_num = WHEEL_ORDER[neigh_idx]
                scores[neigh_num] += weight * (1.0 / (1 + d))
        scores[val] += weight * 1.5
    if scores.sum() == 0:
        return np.ones(37)/37.0
    return scores / scores.sum()

emp = empirical_probabilities(history, decay_half_life)
mark = markov_transition_prob(history)
wheel = wheel_proximity_score(history, decay_half_life)

# --- Modello fisico avanzato (semplificato ma più realistico)

def physical_model_predict(wheel_omega, ball_omega, ball_release_angle, friction_coef=0.01, bounce_sigma_deg=12.0, n_samples=3000):
    """Simula atterraggi con Monte Carlo includendo attrito e rimbalzi stocastici.
    - wheel_omega: rad/s
    - ball_omega: rad/s (iniziale)
    - ball_release_angle: rad
    - friction_coef: coefficiente attrito (pseudoparametro di decelerazione)
    - bounce_sigma_deg: deviazione std (gradi) per rimbalzi casuali sul deflettore
    """
    if wheel_omega is None or ball_omega is None or ball_release_angle is None:
        return np.ones(37)/37.0
    rng = np.random.default_rng(123)
    counts = np.zeros(37)
    sigma = np.deg2rad(max(1.0, bounce_sigma_deg))
    for _ in range(n_samples):
        w_omega = wheel_omega * rng.normal(1.0, 0.02)
        b_omega = ball_omega * rng.normal(1.0, 0.05)
        mu = friction_coef * rng.normal(1.0, 0.1)
        # tempo di atterraggio (stima semplificata)
        t_land = max(0.1, (b_omega / (mu * 10.0)))
        wheel_angle = (w_omega * t_land) % (2*np.pi)
        ball_angle  = (ball_release_angle + b_omega * t_land - 0.5*mu*t_land**2) % (2*np.pi)
        rel = (ball_angle - wheel_angle) % (2*np.pi)
        # rimbalzo casuale
        rel += rng.normal(0.0, sigma)
        rel %= (2*np.pi)
        pocket_idx = int((rel / (2*np.pi)) * 37) % 37
        pocket = WHEEL_ORDER[pocket_idx]
        counts[pocket] += 1
    probs = counts / max(1, counts.sum())
    if probs.sum() == 0:
        return np.ones(37)/37.0
    return probs

# --- Pipeline video avanzata (best-effort, robusta a fallimenti)

class VideoKinematics:
    def __init__(self):
        self.confidence = 0.0
        self.params = {'wheel_omega': None, 'ball_omega': None, 'ball_release_angle': None}

    def process(self, video_bytes, max_frames=400):
        if not OPENCV_AVAILABLE:
            return self.params, 0.0
        try:
            import tempfile, os
            tf = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tf.write(video_bytes)
            tf.flush(); tf.close()
            cap = cv2.VideoCapture(tf.name)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            # Tracking pallina con HoughCircles + Kalman
            kf = cv2.KalmanFilter(4,2)
            kf.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
            kf.transitionMatrix   = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], np.float32)
            kf.processNoiseCov    = np.eye(4, dtype=np.float32)*1e-2
            kf.measurementNoiseCov= np.eye(2, dtype=np.float32)*1e-1

            centers = []
            wheel_angles = []
            ball_angles  = []
            frame_count = 0
            ret, prev = cap.read()
            if not ret:
                cap.release(); os.unlink(tf.name)
                return self.params, 0.0
            gray_prev = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
            h,w = gray_prev.shape
            cx,cy = w//2, h//2  # stima centro (idealmente andrebbe calibrato)

            while frame_count < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # Stima angolo ruota via trasformazione polare e phase correlation
                try:
                    radius = min(cx, cy, w-cx, h-cy) - 10
                    if radius > 30:
                        polar = cv2.warpPolar(gray, (720, 120), (cx,cy), radius, cv2.WARP_FILL_OUTLIERS)
                        col_profile = polar.mean(axis=0)  # profilo lungo la circonferenza
                        # autocorrelazione per tracciare shift
                        if len(wheel_angles)==0:
                            base = col_profile
                            wheel_angles.append(0.0)
                        else:
                            # stima shift via correlazione di fase
                            shift = cv2.phaseCorrelate(np.float32(base), np.float32(col_profile))[0][0]
                            ang = (wheel_angles[-1] + (shift/720.0)*2*np.pi) % (2*np.pi)
                            wheel_angles.append(ang)
                except Exception:
                    pass

                # Detect pallina (edge + HoughCircles)
                try:
                    blur = cv2.GaussianBlur(gray, (7,7), 0)
                    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=20,
                                               param1=80, param2=18, minRadius=4, maxRadius=20)
                    if circles is not None:
                        c = circles[0][0]
                        meas = np.array([[np.float32(c[0])],[np.float32(c[1])]])
                        kf.correct(meas)
                        pred = kf.predict()
                        bx, by = float(pred[0]), float(pred[1])
                    else:
                        pred = kf.predict(); bx,by = float(pred[0]), float(pred[1])
                    centers.append((bx,by))
                    ang = np.arctan2(by-cy, bx-cx) % (2*np.pi)
                    ball_angles.append(ang)
                except Exception:
                    pass

                frame_count += 1

            cap.release(); os.unlink(tf.name)

            # Stime cinematiche
            conf = 0.0
            if len(wheel_angles) > 10:
                angs_w = np.unwrap(np.array(wheel_angles))
                omega_w = np.mean(np.diff(angs_w)) * fps
                self.params['wheel_omega'] = abs(float(omega_w))
                conf += 0.4
            if len(ball_angles) > 10:
                angs_b = np.unwrap(np.array(ball_angles))
                omega_b = np.mean(np.diff(angs_b)) * fps
                self.params['ball_omega'] = abs(float(omega_b))
                self.params['ball_release_angle'] = float(angs_b[0] % (2*np.pi))
                conf += 0.4
            self.confidence = min(1.0, conf)
            return self.params, self.confidence
        except Exception:
            return self.params, 0.0

# --- Auto-calibrazione
if 'autocal' not in st.session_state:
    st.session_state.autocal = {
        'samples': 0,
        'wheel_omega_sum': 0.0,
        'ball_omega_sum': 0.0,
        'release_angle_sum': 0.0,
        'friction_sum': 0.0
    }


def update_autocal(params, friction_est=0.01):
    ac = st.session_state.autocal
    if params.get('wheel_omega') is not None:
        ac['wheel_omega_sum'] += params['wheel_omega']
    if params.get('ball_omega') is not None:
        ac['ball_omega_sum'] += params['ball_omega']
    if params.get('ball_release_angle') is not None:
        ac['release_angle_sum'] += params['ball_release_angle']
    ac['friction_sum'] += friction_est
    ac['samples'] += 1


def get_autocal_params():
    ac = st.session_state.autocal
    if ac['samples'] == 0:
        return None
    s = ac['samples']
    return {
        'wheel_omega': ac['wheel_omega_sum']/s if ac['wheel_omega_sum']>0 else None,
        'ball_omega': ac['ball_omega_sum']/s if ac['ball_omega_sum']>0 else None,
        'ball_release_angle': (ac['release_angle_sum']/s) if ac['release_angle_sum']>0 else None,
        'friction_coef': ac['friction_sum']/s if ac['friction_sum']>0 else 0.01
    }

# --- Esecuzione pipeline video (se abilitata)
physical_probs = None
video_confidence = 0.0
video_params = None

if enable_video:
    st.subheader("Input video")
    if not OPENCV_AVAILABLE:
        st.error("OpenCV non installato: modulo video disabilitato.")
    else:
        uploaded = st.file_uploader("Carica clip ruota/pallina (mp4)")
        if uploaded is not None:
            st.info("Elaborazione video…")
            vk = VideoKinematics()
            video_params, video_confidence = vk.process(uploaded.read())
            st.json({"params": video_params, "confidence": video_confidence})
            # auto-calibrazione
            if enable_autocal and video_confidence > 0.4:
                update_autocal(video_params, friction_est=0.01)
                st.success("Parametri aggiunti all'auto-calibrazione.")

# --- Parametri fisici finali (priorità: video -> auto-calibrazione -> manuale default)
manual_defaults = {'wheel_omega': 2.0, 'ball_omega': 20.0, 'ball_release_angle': 0.0, 'friction_coef': 0.01}

autocal_params = get_autocal_params() if enable_autocal else None

final_phys = manual_defaults.copy()
if video_params is not None:
    final_phys.update({k:v for k,v in video_params.items() if v is not None})
if autocal_params is not None:
    final_phys.update({k:v for k,v in autocal_params.items() if v is not None})

# Calcolo modello fisico se abilitato
if enable_physical:
    physical_probs = physical_model_predict(
        wheel_omega=final_phys.get('wheel_omega'),
        ball_omega=final_phys.get('ball_omega'),
        ball_release_angle=final_phys.get('ball_release_angle'),
        friction_coef=final_phys.get('friction_coef', 0.01),
        bounce_sigma_deg=12.0,
        n_samples=3000
    )

# --- Fusione ibrida con pesi dinamici

def compute_stat_confidence(history_len, min_required):
    if history_len <= 0:
        return 0.0
    return float(np.clip(history_len / max(1, min_required), 0.2, 1.0))

stat_conf = compute_stat_confidence(len(history), min_required)
phys_conf = 0.0
if enable_physical and physical_probs is not None:
    # conf fisica: media tra (video confidence, presenza parametri auto-calibrati)
    ac_bonus = 0.2 if (autocal_params is not None and autocal_params.get('wheel_omega') is not None) else 0.0
    phys_conf = float(np.clip(video_confidence + ac_bonus, 0.2 if video_confidence>0 else 0.0, 1.0))

# distribuzioni parziali
emp = empirical_probabilities(history, decay_half_life)
mark = markov_transition_prob(history)
wheel = wheel_proximity_score(history, decay_half_life)
stat_probs = (0.5*emp + 0.3*mark + 0.2*wheel)
stat_probs = np.maximum(stat_probs, 1e-12); stat_probs /= stat_probs.sum()

if physical_probs is None:
    fused = stat_probs
else:
    # pesi dinamici (normalizzati)
    w_stat = stat_conf
    w_phys = phys_conf
    if w_stat + w_phys == 0:
        w_stat = 1.0
        w_phys = 0.0
    fused = (w_stat*stat_probs + w_phys*physical_probs)
    fused = np.maximum(fused, 1e-12); fused /= fused.sum()

# --- Selezione numeri

def choose_numbers_by_cumulative(prob_dist, threshold=0.2):
    pairs = sorted([(i,p) for i,p in enumerate(prob_dist)], key=lambda x: x[1], reverse=True)
    chosen = []
    cum = 0.0
    for num,p in pairs:
        chosen.append((num,p))
        cum += p
        if cum >= threshold:
            break
    return chosen


def choose_top_n(prob_dist, n=5):
    pairs = sorted([(i,p) for i,p in enumerate(prob_dist)], key=lambda x: x[1], reverse=True)
    return pairs[:n]

if risk_mode.startswith("Cumulativa"):
    chosen = choose_numbers_by_cumulative(fused, threshold=cum_prob_threshold)
else:
    chosen = choose_top_n(fused, n=top_n)

# --- Tabella roulette visuale
st.subheader("Tabella della roulette (0–36)")
zero_style = "background-color: #00a86b; color: white; font-weight:bold; padding:10px; border-radius:6px; text-align:center;"
st.markdown(f"<div style='display:flex; gap:10px; align-items:center'><div style='{zero_style} width:60px;'>0</div><div> </div></div>", unsafe_allow_html=True)

chosen_set = {n for n,_ in chosen}
rows = []
for r in range(12):
    row_html = "<div style='display:flex; gap:6px;'>"
    for colnum in (3,2,1):
        n = colnum + 3*r
        color = "#00a86b" if n==0 else ("#ff0000" if n in RED_NUMBERS else ("#000000" if n in BLACK_NUMBERS else "#777"))
        text_color = "white" if (n in RED_NUMBERS or n in BLACK_NUMBERS or n==0) else "black"
        if n in chosen_set:
            border = "3px solid #ffd700"; transform = "scale(1.08)"
        else:
            border = "1px solid #333333"; transform = "scale(1)"
        cell = f"<div style='background:{color}; color:{text_color}; padding:10px; width:54px; text-align:center; border-radius:6px; border:{border}; transform:{transform};'>{n}</div>"
        row_html += cell
    row_html += "</div>"
    rows.append(row_html)

st.markdown("".join(rows), unsafe_allow_html=True)

# --- Tabelle probabilità
st.subheader("Probabilità stimate per numero — distribuzione fusa")
prob_df = pd.DataFrame({'Numero': NUMBERS, 'Probabilità (%)': (fused*100).round(3)})
prob_df = prob_df.sort_values('Probabilità (%)', ascending=False).reset_index(drop=True)
st.dataframe(prob_df, height=300)

st.subheader("Numeri consigliati")
if chosen:
    chosen_df = pd.DataFrame(chosen, columns=['Numero','Prob'])
    chosen_df['Probabilità (%)'] = (chosen_df['Prob']*100).round(3)
    st.dataframe(chosen_df[['Numero','Probabilità (%)']])
else:
    st.write("Nessun numero suggerito (distribuzione troppo piatta o storico nullo).")

# --- Diagnostica
st.subheader("Diagnostica e contributi")
col1,col2,col3 = st.columns(3)
with col1:
    st.write("**Statistica (emp/markov/wheel)** — top 5")
    d1 = pd.DataFrame({'num':NUMBERS,'p':stat_probs}).sort_values('p', ascending=False).head(5)
    st.table(d1.rename(columns={'num':'Numero','p':'Prob'}).set_index('Numero'))
with col2:
    if physical_probs is not None:
        st.write("**Fisica** — top 5")
        d2 = pd.DataFrame({'num':NUMBERS,'p':physical_probs}).sort_values('p', ascending=False).head(5)
        st.table(d2.rename(columns={'num':'Numero','p':'Prob'}).set_index('Numero'))
    else:
        st.info("Modello fisico non attivo o parametri insufficienti.")
with col3:
    st.write("**Pesi dinamici**")
    st.json({'stat_conf': float(stat_conf), 'phys_conf': float(phys_conf)})

if enable_autocal:
    st.subheader("Auto-calibrazione (stato)")
    st.json(st.session_state.autocal)
    ac_now = get_autocal_params()
    if ac_now:
        st.write("Parametri medi stimati (sessione):")
        st.json(ac_now)

# --- Note
st.markdown("---")
st.caption(
    "Prototipo di ricerca: nessuna garanzia di vincita. Le funzioni video richiedono setup adeguato (inquadratura centrata, buona luce). "
    "Per maggiore accuratezza servono calibrazione della camera e dati reali del tavolo."
)
