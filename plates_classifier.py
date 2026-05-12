"""
=============================================================
Классификация тарелок: грязные vs чистые
PlatesV2 Competition — Few-Shot Learning (20+20 train images)
=============================================================
Подход: HOG-признаки + SVM с аугментацией данных
Причина: PyTorch/TensorFlow недоступны в данной среде,
         поэтому используем классический CV-подход.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # без GUI
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import cv2
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, roc_curve, auc
)
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# КОНСТАНТЫ И ПУТИ
# ─────────────────────────────────────────────
DATA_DIR   = "/home/claude/plates"
TRAIN_DIR  = os.path.join(DATA_DIR, "train")
TEST_DIR   = os.path.join(DATA_DIR, "test")
OUT_DIR    = "/home/claude/output"
os.makedirs(OUT_DIR, exist_ok=True)

# Размер, к которому приводим все изображения
IMG_SIZE = (128, 128)

# Параметры HOG (Histogram of Oriented Gradients)
HOG_ORIENTATIONS  = 9    # число бинов ориентаций
HOG_PPC           = 16   # pixels_per_cell
HOG_CPB           = 2    # cells_per_block

# ─────────────────────────────────────────────
# 1. ЗАГРУЗКА И ПРЕДОБРАБОТКА ДАННЫХ
# ─────────────────────────────────────────────

def load_image(path, size=IMG_SIZE):
    """
    Загружаем изображение и приводим к единому размеру.
    Возвращаем numpy-массив RGB.
    """
    img = Image.open(path).convert("RGB")   # конвертируем в RGB
    img = img.resize(size, Image.LANCZOS)   # ресайз с антиалиасингом
    return np.array(img)


def augment_image(img):
    """
    Аугментация: создаём несколько вариантов одного изображения.
    Это критично, т.к. у нас всего 20 примеров на класс!
    
    Виды аугментаций:
    - Горизонтальное отражение
    - Вращение (-15°, +15°)
    - Небольшое изменение яркости
    - Гауссов шум
    """
    augmented = [img]  # оригинал

    # 1) Горизонтальное отражение
    augmented.append(np.fliplr(img))

    # 2) Вращение на ±15 градусов
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    for angle in [-15, 15]:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h),
                                  flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT)
        augmented.append(rotated)

    # 3) Изменение яркости (×0.8 и ×1.2)
    for factor in [0.8, 1.2]:
        bright = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        augmented.append(bright)

    # 4) Гауссов шум (небольшой)
    noise = np.random.normal(0, 10, img.shape).astype(np.float32)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    augmented.append(noisy)

    return augmented  # 7 вариантов на каждое изображение


def extract_hog_features(img):
    """
    HOG (Histogram of Oriented Gradients) — классический дескриптор для CV.
    Описывает локальные градиенты интенсивности, хорошо улавливает
    текстуры (остатки еды на тарелке).
    
    Дополнительно добавляем цветовую гистограмму (HSV),
    потому что грязная тарелка часто имеет другой цветовой профиль.
    """
    # Конвертируем в оттенки серого для HOG
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Вычисляем HOG-признаки через OpenCV
    hog = cv2.HOGDescriptor(
        _winSize  = (IMG_SIZE[0], IMG_SIZE[1]),
        _blockSize= (HOG_PPC * HOG_CPB, HOG_PPC * HOG_CPB),
        _blockStride=(HOG_PPC, HOG_PPC),
        _cellSize  =(HOG_PPC, HOG_PPC),
        _nbins     = HOG_ORIENTATIONS
    )
    hog_features = hog.compute(gray).flatten()

    # Цветовая гистограмма в пространстве HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [32], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [32], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [32], [0, 256]).flatten()

    # Нормализуем гистограммы
    hist_h /= (hist_h.sum() + 1e-7)
    hist_s /= (hist_s.sum() + 1e-7)
    hist_v /= (hist_v.sum() + 1e-7)

    # Объединяем всё в один вектор
    features = np.concatenate([hog_features, hist_h, hist_s, hist_v])
    return features


def load_train_data(augment=True):
    """
    Загружаем тренировочные данные.
    Если augment=True, применяем аугментацию (x7 больше данных).
    """
    X, y, filenames = [], [], []

    for label_name, label_id in [("cleaned", 0), ("dirty", 1)]:
        folder = os.path.join(TRAIN_DIR, label_name)
        for fname in sorted(os.listdir(folder)):
            if not fname.endswith(".jpg"):
                continue
            path = os.path.join(folder, fname)
            img  = load_image(path)

            if augment:
                imgs = augment_image(img)
            else:
                imgs = [img]

            for aug_img in imgs:
                feats = extract_hog_features(aug_img)
                X.append(feats)
                y.append(label_id)
                filenames.append(f"{label_name}/{fname}")

    X = np.array(X)
    y = np.array(y)
    print(f"  Загружено обучающих примеров: {len(y)}")
    print(f"  cleaned: {(y==0).sum()}, dirty: {(y==1).sum()}")
    print(f"  Размерность признаков: {X.shape[1]}")
    return X, y, filenames


def load_test_data():
    """Загружаем тестовые данные."""
    X, ids = [], []
    test_files = sorted([f for f in os.listdir(TEST_DIR) if f.endswith(".jpg")])
    for fname in test_files:
        path = os.path.join(TEST_DIR, fname)
        img  = load_image(path)
        feats = extract_hog_features(img)
        X.append(feats)
        ids.append(fname.replace(".jpg", ""))
    print(f"  Тестовых примеров: {len(ids)}")
    return np.array(X), ids


# ─────────────────────────────────────────────
# 2. РАЗВЕДЫВАТЕЛЬНЫЙ АНАЛИЗ ДАННЫХ (EDA)
# ─────────────────────────────────────────────

def eda_visualize():
    """
    Визуализируем примеры из датасета и базовую статистику.
    """
    print("\n[EDA] Визуализация датасета...")
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("PlatesV2 — Примеры обучающих изображений", fontsize=16, fontweight='bold')

    gs = gridspec.GridSpec(4, 10, hspace=0.4, wspace=0.1)

    for row, (label_name, label_id) in enumerate([("cleaned", 0), ("dirty", 1)]):
        folder = os.path.join(TRAIN_DIR, label_name)
        files  = sorted([f for f in os.listdir(folder) if f.endswith(".jpg")])[:10]

        # Первые 2 строки — оригинальные изображения
        for col, fname in enumerate(files):
            ax = fig.add_subplot(gs[row * 2, col])
            img = load_image(os.path.join(folder, fname))
            ax.imshow(img)
            ax.axis('off')
            if col == 0:
                ax.set_ylabel(label_name, fontsize=9, rotation=0,
                              labelpad=40, va='center',
                              color='green' if label_id == 0 else 'red')

        # Следующие 2 строки — серые версии (входные для HOG)
        for col, fname in enumerate(files):
            ax = fig.add_subplot(gs[row * 2 + 1, col])
            img  = load_image(os.path.join(folder, fname))
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            ax.imshow(gray, cmap='gray')
            ax.axis('off')

    plt.savefig(os.path.join(OUT_DIR, "01_dataset_samples.png"),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  Сохранено: 01_dataset_samples.png")


def eda_color_histograms():
    """
    Сравниваем цветовые гистограммы чистых и грязных тарелок.
    """
    print("[EDA] Цветовые гистограммы...")

    clean_hists = {"H": [], "S": [], "V": []}
    dirty_hists = {"H": [], "S": [], "V": []}

    for label_name, storage in [("cleaned", clean_hists), ("dirty", dirty_hists)]:
        folder = os.path.join(TRAIN_DIR, label_name)
        for fname in sorted(os.listdir(folder)):
            if not fname.endswith(".jpg"):
                continue
            img = load_image(os.path.join(folder, fname))
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            storage["H"].append(cv2.calcHist([hsv],[0],None,[32],[0,180]).flatten())
            storage["S"].append(cv2.calcHist([hsv],[1],None,[32],[0,256]).flatten())
            storage["V"].append(cv2.calcHist([hsv],[2],None,[32],[0,256]).flatten())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Средние цветовые гистограммы (HSV): чистые vs грязные тарелки",
                 fontsize=13, fontweight='bold')

    for i, (ch, title) in enumerate(zip(["H","S","V"],
                                        ["Оттенок (H)","Насыщенность (S)","Яркость (V)"])):
        ax = axes[i]
        c_mean = np.mean(clean_hists[ch], axis=0)
        d_mean = np.mean(dirty_hists[ch], axis=0)

        ax.fill_between(range(len(c_mean)), c_mean, alpha=0.5,
                        color='green', label='Чистые')
        ax.fill_between(range(len(d_mean)), d_mean, alpha=0.5,
                        color='red',   label='Грязные')
        ax.set_title(title)
        ax.set_xlabel("Бины")
        ax.set_ylabel("Частота")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_color_histograms.png"),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  Сохранено: 02_color_histograms.png")


def eda_augmentation_example():
    """Показываем пример аугментации."""
    print("[EDA] Пример аугментации...")
    folder = os.path.join(TRAIN_DIR, "dirty")
    sample = load_image(os.path.join(folder, "0000.jpg"))
    augs   = augment_image(sample)
    labels = ["Оригинал","Отражение","Поворот -15°","Поворот +15°",
              "Темнее","Светлее","Шум"]

    fig, axes = plt.subplots(1, 7, figsize=(18, 3))
    fig.suptitle("Аугментация данных (пример: грязная тарелка)",
                 fontsize=13, fontweight='bold')
    for ax, aug_img, lbl in zip(axes, augs, labels):
        ax.imshow(aug_img)
        ax.set_title(lbl, fontsize=9)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_augmentation.png"),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  Сохранено: 03_augmentation.png")


# ─────────────────────────────────────────────
# 3. ПОСТРОЕНИЕ И ОБУЧЕНИЕ МОДЕЛИ
# ─────────────────────────────────────────────

def build_pipeline():
    """
    Pipeline:
      1. StandardScaler  — нормализация признаков (важно для SVM)
      2. PCA             — снижение размерности, уменьшает переобучение
      3. SVM (RBF ядро)  — основная модель
    
    Почему SVM?
    - Хорошо работает при малом числе обучающих примеров
    - Ядровые методы позволяют разделять нелинейные классы
    - Устойчив к высокой размерности (важно при HOG)
    """
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca",    PCA(n_components=50, random_state=42)),
        ("svm",    SVC(kernel='rbf', C=10, gamma='scale',
                       probability=True, random_state=42))
    ])
    return pipeline


def cross_validate_model(pipeline, X, y):
    """
    Кросс-валидация: оцениваем модель честно.
    Используем StratifiedKFold, чтобы в каждом фолде было
    одинаковое соотношение классов.
    """
    print("\n[Обучение] Кросс-валидация (5 folds)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv,
                              scoring='accuracy', n_jobs=-1)
    print(f"  Accuracy по фолдам: {scores}")
    print(f"  Средняя accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
    return scores


def train_final_model(pipeline, X, y):
    """Обучаем итоговую модель на всех данных."""
    print("[Обучение] Обучение финальной модели...")
    pipeline.fit(X, y)
    print("  Готово!")
    return pipeline


def evaluate_on_train(pipeline, X, y):
    """
    Оценка на обучающей выборке.
    (При малом датасете это информативно, но нужно помнить об оверфите)
    """
    y_pred = pipeline.predict(X)
    y_prob = pipeline.predict_proba(X)[:, 1]
    acc    = accuracy_score(y, y_pred)
    print(f"\n[Оценка] Accuracy на train: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y, y_pred, target_names=["cleaned","dirty"]))
    return y_pred, y_prob


# ─────────────────────────────────────────────
# 4. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ
# ─────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, title="Матрица ошибок"):
    """Рисуем матрицу ошибок."""
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.colorbar(im, ax=ax)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["cleaned","dirty"]); ax.set_yticklabels(["cleaned","dirty"])
    ax.set_xlabel("Предсказание", fontsize=12)
    ax.set_ylabel("Истина", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center',
                    fontsize=18,
                    color='white' if cm[i,j] > cm.max()/2 else 'black')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_confusion_matrix.png"),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  Сохранено: 04_confusion_matrix.png")


def plot_cv_scores(cv_scores):
    """График результатов кросс-валидации."""
    fig, ax = plt.subplots(figsize=(8, 4))
    folds = range(1, len(cv_scores)+1)
    bars  = ax.bar(folds, cv_scores, color=['#2ecc71' if s >= 0.9 else '#e74c3c' for s in cv_scores],
                   edgecolor='black', alpha=0.8)
    ax.axhline(cv_scores.mean(), color='navy', linewidth=2,
               linestyle='--', label=f'Среднее: {cv_scores.mean():.3f}')
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Фолд", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Кросс-валидация: Accuracy по фолдам", fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    for bar, score in zip(bars, cv_scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "05_cv_scores.png"),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  Сохранено: 05_cv_scores.png")


def plot_roc_curve(y_true, y_prob):
    """ROC-кривая."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc     = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2,
            label=f'ROC (AUC = {roc_auc:.3f})')
    ax.plot([0,1],[0,1], color='navy', lw=1, linestyle='--', label='Случайный классификатор')
    ax.set_xlim([0,1]); ax.set_ylim([0,1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC-кривая", fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "06_roc_curve.png"),
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Сохранено: 06_roc_curve.png  (AUC = {roc_auc:.3f})")


def plot_error_analysis(y_true, y_pred, filenames, X, pipeline):
    """
    Анализ ошибок: показываем, какие изображения модель
    классифицировала неправильно.
    """
    # Находим ошибки (только оригиналы — каждое 7-е: аугментация x7)
    # Берём каждый 7-й индекс (оригинальные изображения)
    orig_indices = list(range(0, len(y_true), 7))
    errors = []
    for idx in orig_indices:
        if y_true[idx] != y_pred[idx]:
            errors.append(idx)

    if not errors:
        print("  Ошибок на оригинальных примерах нет!")
        return

    print(f"  Ошибок на оригинальных примерах: {len(errors)}")
    label_map = {0: "cleaned", 1: "dirty"}

    n_show = min(len(errors), 6)
    fig, axes = plt.subplots(1, n_show, figsize=(3*n_show, 3))
    fig.suptitle("Ошибочно классифицированные изображения", fontsize=13, fontweight='bold')
    if n_show == 1:
        axes = [axes]
    for ax, idx in zip(axes, errors[:n_show]):
        fname = filenames[idx]
        label_name = fname.split("/")[0]
        path  = os.path.join(TRAIN_DIR, fname)
        img   = load_image(path)
        ax.imshow(img)
        ax.set_title(f"Истина: {label_map[y_true[idx]]}\nПред: {label_map[y_pred[idx]]}",
                     fontsize=9, color='red')
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "07_error_analysis.png"),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  Сохранено: 07_error_analysis.png")


def plot_pca_visualization(X, y, pipeline):
    """
    Визуализируем данные в пространстве первых двух компонент PCA.
    Помогает понять, насколько хорошо классы разделены.
    """
    print("[Визуализация] PCA 2D-проекция...")
    X_scaled = pipeline.named_steps['scaler'].transform(X)
    X_pca    = pipeline.named_steps['pca'].transform(X_scaled)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {0: '#27ae60', 1: '#e74c3c'}
    labels = {0: 'Чистые', 1: 'Грязные'}
    for cls in [0, 1]:
        mask = y == cls
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=colors[cls], label=labels[cls],
                   alpha=0.6, s=30, edgecolors='black', linewidths=0.3)
    ax.set_xlabel("PC1", fontsize=12)
    ax.set_ylabel("PC2", fontsize=12)
    ax.set_title("PCA-визуализация признаков (2 компоненты)", fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "08_pca_visualization.png"),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  Сохранено: 08_pca_visualization.png")


def plot_prediction_confidence(y_prob_test):
    """Гистограмма уверенности предсказаний на тестовой выборке."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(y_prob_test, bins=30, color='steelblue', edgecolor='black', alpha=0.8)
    ax.axvline(0.5, color='red', linewidth=2, linestyle='--', label='Порог 0.5')
    ax.set_xlabel("P(dirty)", fontsize=12)
    ax.set_ylabel("Количество", fontsize=12)
    ax.set_title("Уверенность модели на тестовых примерах", fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "09_test_confidence.png"),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  Сохранено: 09_test_confidence.png")


# ─────────────────────────────────────────────
# 5. ГЕНЕРАЦИЯ SUBMISSION
# ─────────────────────────────────────────────

def generate_submission(pipeline, X_test, test_ids):
    """Создаём файл для сабмита на Kaggle."""
    y_pred  = pipeline.predict(X_test)
    y_prob  = pipeline.predict_proba(X_test)[:, 1]
    label_map = {0: "cleaned", 1: "dirty"}
    labels = [label_map[p] for p in y_pred]

    df = pd.DataFrame({"id": test_ids, "label": labels})
    sub_path = os.path.join(OUT_DIR, "submission.csv")
    df.to_csv(sub_path, index=False)
    print(f"\n[Submission] Сохранено: submission.csv")
    print(f"  Всего: {len(df)} | cleaned: {(df.label=='cleaned').sum()} | dirty: {(df.label=='dirty').sum()}")
    return y_prob


# ─────────────────────────────────────────────
# MAIN — ЗАПУСКАЕМ ВСЁ
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  КЛАССИФИКАЦИЯ ТАРЕЛОК: ГРЯЗНЫЕ vs ЧИСТЫЕ")
    print("  PlatesV2 Competition | HOG + SVM Pipeline")
    print("=" * 60)

    # ── EDA ──────────────────────────────────
    print("\n[1/5] Разведывательный анализ данных...")
    eda_visualize()
    eda_color_histograms()
    eda_augmentation_example()

    # ── ДАННЫЕ ───────────────────────────────
    print("\n[2/5] Загрузка и предобработка данных...")
    X_train, y_train, filenames = load_train_data(augment=True)
    X_test,  test_ids           = load_test_data()

    # ── ОБУЧЕНИЕ ─────────────────────────────
    print("\n[3/5] Обучение модели...")
    pipeline  = build_pipeline()
    cv_scores = cross_validate_model(pipeline, X_train, y_train)
    pipeline  = train_final_model(pipeline, X_train, y_train)

    # ── ОЦЕНКА ───────────────────────────────
    print("\n[4/5] Оценка и анализ...")
    y_pred_tr, y_prob_tr = evaluate_on_train(pipeline, X_train, y_train)

    plot_confusion_matrix(y_train, y_pred_tr)
    plot_cv_scores(cv_scores)
    plot_roc_curve(y_train, y_prob_tr)
    plot_error_analysis(y_train, y_pred_tr, filenames, X_train, pipeline)
    plot_pca_visualization(X_train, y_train, pipeline)

    # ── ПРЕДСКАЗАНИЕ НА ТЕСТЕ ────────────────
    print("\n[5/5] Предсказание и submission...")
    y_prob_test = generate_submission(pipeline, X_test, test_ids)
    plot_prediction_confidence(y_prob_test)

    # ── ИТОГОВАЯ СВОДКА ──────────────────────
    print("\n" + "=" * 60)
    print("  ИТОГИ")
    print("=" * 60)
    print(f"  CV Accuracy (среднее): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"  Train Accuracy:        {accuracy_score(y_train, y_pred_tr):.4f}")
    print(f"  Результаты сохранены в: {OUT_DIR}/")
    print("=" * 60)

    return cv_scores, y_pred_tr, y_prob_tr


if __name__ == "__main__":
    np.random.seed(42)
    cv_scores, y_pred, y_prob = main()
