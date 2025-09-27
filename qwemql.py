import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import time

# -------------------------------
# 1. Генерация синтетических данных (как с реального монитора)
# -------------------------------
def generate_live_ctg_data(duration_sec=900):
    """Генерирует 15 минут реалистичных КТГ-данных"""
    t = np.arange(0, duration_sec)
    baseline = 140
    bpm = baseline + np.random.normal(0, 8, len(t))
    uterus = 20 + np.random.normal(0, 5, len(t))
    
    # Добавим схватки и децелерации
    for i in range(200, duration_sec, 300):
        if i + 60 < duration_sec:
            uterus[i:i+60] = 60 * np.hanning(60)
            decel_start = i + 20
            if decel_start + 30 < duration_sec:
                bpm[decel_start:decel_start+30] -= np.linspace(0, 25, 30) * np.hanning(30)
    
    return pd.DataFrame({'time_sec': t, 'bpm': bpm, 'uterus': uterus})

# -------------------------------
# 2. Улучшенное извлечение признаков (как в CTGNet)
# -------------------------------
def extract_features(df):
    if len(df) < 10:
        return None
    
    bpm = df['bpm'].values
    time_sec = df['time_sec'].values
    baseline_approx = np.median(bpm)
    
    # Находим акцелерации и децелерации
    accel_peaks, _ = find_peaks(bpm, height=baseline_approx + 15, distance=15)
    decel_valleys, _ = find_peaks(-bpm, height=-(baseline_approx - 15), distance=15)
    
    # Маска: True — это НЕ акцелерация/децелерация
    mask = np.ones(len(bpm), dtype=bool)
    for i in accel_peaks:
        start = max(0, i - 15)
        end = min(len(bpm), i + 15)
        mask[start:end] = False
    for i in decel_valleys:
        start = max(0, i - 15)
        end = min(len(bpm), i + 15)
        mask[start:end] = False
    
    # База и вариабельность — только по "чистым" точкам
    if np.sum(mask) > 10:
        baseline = np.median(bpm[mask])
        variability = np.std(bpm[mask])
    else:
        baseline = baseline_approx
        variability = np.std(bpm)
    
    # Поздние децелерации (сопоставление с тонусом)
    uterus = df['uterus'].values
    uterus_peaks, _ = find_peaks(uterus, height=np.percentile(uterus, 75), distance=30)
    late_decel = 0
    for dp in decel_valleys:
        prior_peaks = uterus_peaks[uterus_peaks < dp]
        if len(prior_peaks) > 0 and (dp - prior_peaks[-1] > 10):
            late_decel += 1
    
    return {
        'baseline_bpm': round(baseline, 1),
        'variability': round(variability, 1),
        'accel_count': len(accel_peaks),
        'decel_count': len(decel_valleys),
        'late_decel_count': late_decel,
        'mean_uterus': round(uterus.mean(), 1),
        'contractions_per_10min': round(len(uterus_peaks) * 600 / (time_sec[-1] - time_sec[0]), 1) if len(time_sec) > 1 else 0,
        'accel_peaks': accel_peaks,
        'decel_valleys': decel_valleys,
        'time_sec': time_sec
    }

# -------------------------------
# 3. Классификация по FIGO 2015
# -------------------------------
def classify_ctg(features):
    if (features['baseline_bpm'] < 100 or 
        features['variability'] < 3 or 
        features['late_decel_count'] > 0):
        return "Патологическая"
    elif (110 <= features['baseline_bpm'] <= 160 and
          features['variability'] >= 5 and
          features['accel_count'] > 0):
        return "Нормальная"
    else:
        return "Сомнительная"

# -------------------------------
# 4. Расчёт риска (по правилам врача)
# -------------------------------
def calculate_risk_score(features):
    score = 0
    if features['late_decel_count'] > 0:
        score += 50
    if features['variability'] < 5:
        score += 30
    if features['baseline_bpm'] < 110:
        score += 20
    if features['decel_count'] > 2:
        score += 20
    return min(score, 100)

# -------------------------------
# 5. Эмулятор в реальном времени
# -------------------------------
def run_realtime_emulator():
    print("🚀 Запуск эмулятора КТГ в реальном времени...")
    print("Обновление данных: каждую секунду")
    print("Анализ риска: каждую минуту")
    print("Для остановки закройте окно графика.\n")

    full_data = generate_live_ctg_data(duration_sec=900)
    current_index = 0
    last_analysis_time = 0

    plt.ion()
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), gridspec_kw={'height_ratios': [1, 1, 1, 0.3]})
    fig.suptitle('КТГ-МОНИТОР: Реальное время', fontsize=16, fontweight='bold')

    line_bpm, = axes[0].plot([], [], 'r-', linewidth=1.5)
    line_uterus, = axes[1].plot([], [], 'b-', linewidth=1.5)
    line_risk, = axes[2].plot([], [], 'm-', linewidth=2)

    axes[0].set_ylabel('ЧСС (уд/мин)', fontsize=10)
    axes[0].set_ylim(50, 240)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel('Тонус (мм рт.ст.)', fontsize=10)
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, alpha=0.3)

    axes[2].set_ylabel('Риск (%)', fontsize=10)
    axes[2].set_ylim(0, 100)
    axes[2].grid(True, alpha=0.3)
    axes[2].axhspan(0, 25, color='green', alpha=0.1)
    axes[2].axhspan(25, 70, color='yellow', alpha=0.1)
    axes[2].axhspan(70, 100, color='red', alpha=0.1)
    axes[2].axhline(y=25, color='green', linestyle='--', linewidth=1)
    axes[2].axhline(y=70, color='red', linestyle='--', linewidth=1)

    axes[3].axis('off')
    analysis_text = axes[3].text(0.02, 0.5, "Ожидание данных...", 
                                fontsize=10, va='center', fontfamily='monospace',
                                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))

    axes[2].set_xlabel('Время (сек)', fontsize=10)
    plt.tight_layout()
    plt.show()

    risk_history = []
    time_history = []

    try:
        while current_index < len(full_data):
            current_df = full_data.iloc[:current_index+1]
            t = current_df['time_sec'].values
            bpm = current_df['bpm'].values
            uterus = current_df['uterus'].values

            line_bpm.set_data(t, bpm)
            line_uterus.set_data(t, uterus)

            # Анализ каждую минуту
            if current_index - last_analysis_time >= 60 and len(current_df) >= 60:
                features = extract_features(current_df)
                if features:
                    risk = calculate_risk_score(features)
                    ctg_class = classify_ctg(features)
                    risk_history.append(risk)
                    time_history.append(t[-1])
                    line_risk.set_data(time_history, risk_history)

                    # Отметить акцелерации и децелерации
                    axes[0].clear()
                    axes[0].plot(t, bpm, 'r-', linewidth=1.5)
                    for peak in features['accel_peaks']:
                        if peak < len(t):
                            axes[0].axvline(x=t[peak], color='green', linestyle='--', alpha=0.7)
                    for valley in features['decel_valleys']:
                        if valley < len(t):
                            axes[0].axvline(x=t[valley], color='red', linestyle='--', alpha=0.7)
                    axes[0].set_ylabel('ЧСС (уд/мин)', fontsize=10)
                    axes[0].set_ylim(50, 240)
                    axes[0].grid(True, alpha=0.3)

                    # Обновить аналитику
                    analysis_str = (
                        f"Баз. ритм: {features['baseline_bpm']} | "
                        f"Вариаб.: {features['variability']} | "
                        f"Акцел.: {features['accel_count']} | "
                        f"Децел.: {features['decel_count']} (поздних: {features['late_decel_count']}) | "
                        f"Тонус: {features['mean_uterus']} | "
                        f"Схватки: {features['contractions_per_10min']}/10 мин | "
                        f"Риск: {risk}% | "
                        f"Класс: {ctg_class}"
                    )
                    analysis_text.set_text(analysis_str)
                    analysis_text.set_color('red' if ctg_class == "Патологическая" else 'orange' if ctg_class == "Сомнительная" else 'green')

                    last_analysis_time = current_index

            # Масштаб по X (последние 5 минут)
            if len(t) > 300:
                axes[0].set_xlim(t[-300], t[-1])
                axes[1].set_xlim(t[-300], t[-1])
                axes[2].set_xlim(t[-300], t[-1])
            else:
                axes[0].set_xlim(0, max(60, t[-1]))
                axes[1].set_xlim(0, max(60, t[-1]))
                axes[2].set_xlim(0, max(60, t[-1]))

            fig.canvas.draw()
            fig.canvas.flush_events()
            
            current_index += 1
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")
    finally:
        plt.ioff()

# -------------------------------
# 6. Запуск
# -------------------------------
if __name__ == "__main__":
    run_realtime_emulator()