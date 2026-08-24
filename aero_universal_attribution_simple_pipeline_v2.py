"""
AEROBLADE + Universal Attribution 
============================================================
Clean pipeline that uses a similar Seen/Unseen split of Table 1 of the paper
"Are CLIP features all you need for Universal Synthetic Image Origin
Attribution?" [1], but using the hybrid feature pool AEROBLADE 
(from "AEROBLADE: Training-Free Detection of Latent Diffusion Images 
Using Autoencoder Reconstruction Error" [2]) + CLIP instead of only CLIP.

USED SPLIT:
    - Seen Real:  real images (ImageNet)
    - Seen Fake:  wukong, Midjourney, VQDM               -> used in training
    - Unseen Fake: glide, ADM, SD1.5, BigGAN             -> NEVER in training, used only
                                                            to test Open-Set rejection

METHOD: simplification of the main method of the papers -
    - Feature extraction: the AEROBLADE reconstruction error (3 AutoEncoders)
      is combined with the CLIP embeddings (instead of using only CLIP)
    - Classifier: Logistic Regression (Linear Probe)
    - Open-Set Rejection: threshold on the maximum confidence (MSP)
"""

import os
import torch
import torchvision.transforms as transforms
import numpy as np
import lpips
from diffusers import AutoencoderKL, VQModel
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, accuracy_score, roc_auc_score
from sklearn.preprocessing import label_binarize
from transformers import CLIPModel, CLIPProcessor
from datasets import load_dataset
from PIL import Image
import random
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================================================================
# 1. CONFIGURATION
# =========================================================================

CLASSIFIER_TYPE = "linear_probe" # "knn"

# How many images per class to download. The paper [1] uses 4000 per class (=36,000 total) 
N_PER_CLASS = 2000         # test with 2000 -> 16000 images in total
TRAIN_TEST_SPLIT = 0.8     # 80% of "seen" images for training, 20% for test

# Where to save the downloaded images
DATA_ROOT = os.path.expanduser("~/Generative-Models-Project/GenImage_split1")

# Splitting Seen/Unseen classes
SEEN_FAKE_GENERATORS = ["Wukong", "Midjourney", "VQDM"]
UNSEEN_FAKE_GENERATORS = ["GLIDE", "ADM", "SD15", "BigGAN"]

HF_DATASET_ID = "TheKernel01/Tiny-GenImage"

GENERATOR_NAME_TO_ID = {
    "Real": 0, "ADM": 1, "BigGAN": 2, "GLIDE": 3,
    "Midjourney": 4, "SD15": 6, "VQDM": 7, "Wukong": 8,
}

# =========================================================================
# 2. STREAMING
# =========================================================================

def prepare_split1_dataset(data_root, n_per_class):
    """
    It reads the dataset stream once and sorts the images
    into their respective folders until all of them have reached the quota.
    """
    all_classes = ["Real"] + SEEN_FAKE_GENERATORS + UNSEEN_FAKE_GENERATORS
    folders = {}
    target_counts = {}

    print("\n[*] Checking the dataset folders...")
    for class_name in all_classes:
        folder = os.path.join(data_root, class_name)
        os.makedirs(folder, exist_ok=True)
        folders[class_name] = folder
        
        n_existing = len(os.listdir(folder))
        target_counts[class_name] = n_existing
        
        if n_existing >= n_per_class:
            print(f"[+] '{class_name}' already present ({n_existing} images).")
        else:
            print(f"[-] '{class_name}' needs {n_per_class - n_existing} more images.")

    if all(count >= n_per_class for count in target_counts.values()):
        print("[+] All downloads are complete!")
        return folders

    print("\n[*] Starting streaming with SHUFFLE to ensure semantic variety...")
    
    dataset_stream = load_dataset(
        HF_DATASET_ID, 
        split="train", 
        streaming=True
    ).shuffle(seed=42, buffer_size=10000) 

    ID_TO_NAME = {v: k for k, v in GENERATOR_NAME_TO_ID.items() if k in all_classes}

    for example in dataset_stream:
        gen_id = example["generator"]
        
        if gen_id in ID_TO_NAME:
            class_name = ID_TO_NAME[gen_id]
            
            if target_counts[class_name] < n_per_class:
                folder = folders[class_name]
                image = example["image"].convert("RGB")
                
                file_path = os.path.join(folder, f"{target_counts[class_name]:05d}.png")
                image.save(file_path)
                target_counts[class_name] += 1
                
                # It displays an update every 50 images to show that it's working
                if target_counts[class_name] % 50 == 0:
                    print(f"    -> Downloaded {target_counts[class_name]}/{n_per_class} images for {class_name}")
            
        if all(count >= n_per_class for count in target_counts.values()):
            print("[+] Download of all classes completed successfully!")
            break

    return folders

# =========================================================================
# 3. PIPELINE: AEROBLADE (multi-AE) + CLIP + Linear Probe
# =========================================================================

class AeroBladePipeline:

    def __init__(self, classifier_type, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        print(f"[*] Device: {self.device}")

        # --- 3.1 Load AutoEncoders (AEROBLADE component) ---
        print("[*] Loading AutoEncoders...")
        self.autoencoders = {
            # 1. SD1: Represents the whole SD 1.x family (Continuous Latent Space)
            "SD_1_4": ("VAE", AutoencoderKL.from_pretrained(
                "CompVis/stable-diffusion-v1-4", subfolder="vae", torch_dtype=torch.float32
            ).to(device)),

            # 2. SD2: Crucial for indirectly detecting Midjourney images
            "SD_2_1": ("VAE", AutoencoderKL.from_pretrained(
                "sd2-community/stable-diffusion-2-1", subfolder="vae", torch_dtype=torch.float32
            ).to(device)),

            # 3. KD2.1: Represents Vector Quantized spaces (Discrete Latent Space), useful for VQDM
            "KD_2_1": ("VQ-VAE", VQModel.from_pretrained(
                "kandinsky-community/kandinsky-2-1", subfolder="movq"
            ).to(device)),
        }
        for _, ae in self.autoencoders.values():
            ae.eval()
        print(f"[+] {len(self.autoencoders)} AutoEncoders loaded.")

        # --- 3.2 Load LPIPS (to measure reconstruction error) ---
        print("[*] Loading LPIPS...")
        self.lpips = lpips.LPIPS(net='vgg').to(device)
        self.lpips.eval()

        # --- 3.3 Load CLIP (Universal Attribution component) ---
        print("[*] Loading CLIP...")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_model.eval()

        # --- 3.4 Classifier ---
        self.classifier_type = classifier_type
        if self.classifier_type == "knn":
            print("[*] Init: K-Nearest Neighbors (k=15)")
            self.classifier = KNeighborsClassifier(n_neighbors=15, weights='uniform')
        else:
            print("[*] Init: Linear Probe (Logistic Regression)")
            self.classifier = LogisticRegression(solver='lbfgs', max_iter=2000, multi_class='multinomial')

        self.scaler = StandardScaler()
        self.confidence_threshold = 0.5
        self.known_classes = []
        self.label_names = {}


        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    # -------------------------------------------------------------------
    # FEATURE EXTRACTION
    # -------------------------------------------------------------------
    def extract_features(self, image_path):
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception:
            return None

        img_tensor = self.transform(img).unsqueeze(0).to(self.device).float()
        feature = []

        with torch.no_grad():
            for ae_name, (ae_type, ae) in self.autoencoders.items():
                if ae_type == "VAE":
                    latent = ae.encode(img_tensor).latent_dist.sample()
                else:
                    latent = ae.encode(img_tensor).latents

                reconstruction = ae.decode(latent).sample

                error = self.lpips(img_tensor, reconstruction).item()
                feature.append(error)

                pixel_error = (img_tensor - reconstruction).abs().mean().item()
                feature.append(pixel_error)

        # --- Universal Attribution part: CLIP embedding ---
        with torch.no_grad():
            inputs = self.clip_processor(images=img, return_tensors="pt").to(self.device)
            clip_out = self.clip_model.get_image_features(**inputs)
            
            if hasattr(clip_out, "pooler_output"):
                clip_embedding = clip_out.pooler_output
            elif isinstance(clip_out, tuple):
                clip_embedding = clip_out[0]
            else:
                clip_embedding = clip_out
                
            feature.extend(clip_embedding.cpu().numpy().flatten().tolist())

        return np.array(feature)

    def extract_features_batch(self, path_list, label_list):
        X, y = [], []
        for path, label in tqdm(zip(path_list, label_list), total=len(path_list)):
            f = self.extract_features(path)
            if f is not None:
                X.append(f)
                y.append(label)
        return np.array(X), np.array(y)

    # -------------------------------------------------------------------
    # TRAINING
    # -------------------------------------------------------------------
    def train(self, train_paths, train_labels, class_names, cache_file=None):
        self.label_names = class_names

        if cache_file and os.path.exists(cache_file):
            print(f"[*] Loading features from cache: {cache_file}")
            data = np.load(cache_file)
            X, y = data["X"], data["y"]
        else:
            print(f"[*] Extracting features for {len(train_paths)} training images...")
            X, y = self.extract_features_batch(train_paths, train_labels)
            if cache_file:
                np.savez(cache_file, X=X, y=y)

        X_scaled = self.scaler.fit_transform(X)
        print("[*] Training Classifier...")
        self.classifier.fit(X_scaled, y)
        self.known_classes = self.classifier.classes_

        train_acc = self.classifier.score(X_scaled, y)
        print(f"[+] Train Accuracy: {train_acc:.4f}")

        probs = self.classifier.predict_proba(X_scaled)
        self.confidence_threshold = np.percentile(np.max(probs, axis=1), 10)
        print(f"[+] Confidence threshold for rejection: {self.confidence_threshold:.4f}")

    # -------------------------------------------------------------------
    # EVALUATION
    # -------------------------------------------------------------------
    def evaluate(self, image_paths, true_labels, cache_file=None):
        if cache_file and os.path.exists(cache_file):
            print(f"[*] Loading features from cache: {cache_file}")
            data = np.load(cache_file)
            X, y = data["X"], data["y"]
        else:
            print(f"[*] Extracting features for {len(image_paths)} images...")
            X, y = self.extract_features_batch(image_paths, true_labels)
            if cache_file:
                np.savez(cache_file, X=X, y=y)

        X_scaled = self.scaler.transform(X)
        probs = self.classifier.predict_proba(X_scaled)
        confidence_max = np.max(probs, axis=1)
        pred_idx = np.argmax(probs, axis=1)
        pred_label = self.classifier.classes_[pred_idx]

        final_pred = np.where(confidence_max < self.confidence_threshold, -1, pred_label)

        return {
            "y_true": y,
            "y_pred": final_pred,
            "probs": probs,
            "confidence": confidence_max,
        }

# =========================================================================
# 4. PLOTS & METRICS
# =========================================================================

def plot_confusion_matrix(y_true, y_pred, class_names, known_classes, save_path):
    labels = list(known_classes) + [-1]
    names = [class_names[c] for c in known_classes] + ["REJECTED"]

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(1.3 * len(labels) + 3, 1.3 * len(labels) + 2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion Matrix (Seen classes)")

    color_threshold = cm.max() / 2 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > color_threshold else "black")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {save_path}")

def plot_roc_curves(y_true, probs, known_classes, class_names, save_path):
    y_true_bin = label_binarize(y_true, classes=known_classes)

    fig, ax = plt.subplots(figsize=(7, 6))
    for i, c in enumerate(known_classes):
        if y_true_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], probs[:, i])
        auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{class_names[c]} (AUC={auc_val:.3f})")

    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (Seen classes)")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {save_path}")

def plot_rejection_rates(rejection_seen, rejection_unseen, save_path):
    names = list(rejection_seen.keys()) + list(rejection_unseen.keys())
    values = list(rejection_seen.values()) + list(rejection_unseen.values())
    colors = ["steelblue"] * len(rejection_seen) + ["crimson"] * len(rejection_unseen)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, values, color=colors)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rejection Rate")
    ax.set_title("Rejection Rate: Seen (blue, should be low) vs Unseen (red, should be high)")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {save_path}")

def plot_confidence_histogram(conf_seen_per_class, conf_unseen, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, conf in conf_seen_per_class.items():
        ax.hist(conf, bins=20, alpha=0.5, label=name)
    ax.hist(conf_unseen, bins=20, histtype="step", linewidth=2, color="black", label="Unseen (aggregated)")
    ax.set_xlabel("Confidence (max softmax probability)")
    ax.set_ylabel("Count")
    ax.set_title("Confidence Distribution: Seen vs Unseen")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {save_path}")

# --- 4.5 OSCR COMPUTATION (From Cioni et al.) ---
def compute_oscr(pred_k, pred_u, labels, out_curve=False):
    results = {}

    x1, x2 = np.max(pred_k, axis=1), np.max(pred_u, axis=1)  # known predictions, unknown predictions
    pred = np.argmax(pred_k, axis=1) # get the predictions
    m_x1 = np.zeros(len(x1))
    m_x1[pred == labels] = 1

    k_target = np.concatenate((m_x1, np.zeros(len(x2))), axis=0)
    u_target = np.concatenate((np.zeros(len(x1)), np.ones(len(x2))), axis=0)
    predict = np.concatenate((x1, x2), axis=0)
    n = len(predict)

    CCR = [0 for x in range(n + 2)]
    FPR = [0 for x in range(n + 2)]

    idx = predict.argsort()
    s_k_target = k_target[idx]
    s_u_target = u_target[idx]

    for k in range(n - 1):
        CC = s_k_target[k + 1:].sum()
        FP = s_u_target[k:].sum()

        CCR[k] = float(CC) / float(len(x1))
        FPR[k] = float(FP) / float(len(x2))

    fpr95_pos = np.abs(np.asarray(FPR) - .05).argmin()
    ccr_at_fpr05 = np.asarray(CCR)[fpr95_pos]

    CCR[n] = 0.0
    FPR[n] = 0.0
    CCR[n + 1] = 1.0
    FPR[n + 1] = 1.0

    ROC = sorted(zip(FPR, CCR), reverse=True)
    OSCR = 0

    for j in range(n + 1):
        h = ROC[j][0] - ROC[j + 1][0]
        w = (ROC[j][1] + ROC[j + 1][1]) / 2.0
        OSCR = OSCR + h * w

    results['fpr'] = FPR
    results['ccr'] = CCR
    results['oscr'] = OSCR
    results['ccr@fpr05'] = ccr_at_fpr05
    results['fpr95_pos'] = fpr95_pos

    return results

# --- 4.6 EVALUATION WRAPPER & TABLE PRINTER ---
def compute_paper_metrics(seen_results, unseen_results, pipeline, model_name="Ours (Hybrid)", output_dir="results"):
    """
    Evaluates Closed-Set Accuracy, Open-Set AUROC and OSCR,
    Saves the metrics table to a .txt file.
    """
    class_to_idx = {cls: idx for idx, cls in enumerate(pipeline.known_classes)}
    mapped_labels = np.array([class_to_idx[l] for l in seen_results["y_true"]])

    preds_seen_idx = np.argmax(seen_results["probs"], axis=1)
    acc = accuracy_score(mapped_labels, preds_seen_idx) * 100

    x1 = np.max(seen_results["probs"], axis=1)
    x2 = np.max(unseen_results["probs"], axis=1)
    y_true_ood = np.concatenate([np.ones(len(x1)), np.zeros(len(x2))])
    scores_ood = np.concatenate([x1, x2])
    auroc = roc_auc_score(y_true_ood, scores_ood) * 100

    oscr_dict = compute_oscr(seen_results["probs"], unseen_results["probs"], mapped_labels)
    oscr = oscr_dict['oscr'] * 100

    table_output = (
        "\n" + "=" * 65 + "\n"
        "Table 2: Diffusion Models Open Set Origin Attribution (GenImage)\n"
        + "=" * 65 + "\n"
        f"{'Method':<25} | {'Acc.':<10} | {'AUC':<10} | {'OSCR':<10}\n"
        + "-" * 65 + "\n"
        f"{model_name:<25} | {acc:.2f}      | {auroc:.2f}      | {oscr:.2f}\n"
        + "=" * 65 + "\n"
    )

    print(table_output)

    # Saving on .txt file
    os.makedirs(output_dir, exist_ok=True)
    txt_filename = f"metrics_table_{pipeline.classifier_type}.txt"
    with open(os.path.join(output_dir, txt_filename), "w") as f:
        f.write(table_output)
    print(f"[+] Table saved to {os.path.join(output_dir, txt_filename)}")

    return acc, auroc, oscr

# =========================================================================
# 5. MAIN
# =========================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("AEROBLADE + Universal Attribution")
    print("=" * 70)

    # --- 5.1 Download (via streaming) the needed images ---
    folders = prepare_split1_dataset(DATA_ROOT, N_PER_CLASS)

    # --- 5.2 Build lists of paths and labels for Seen classes ---
    seen_class_names = {0: "Real", 1: "Wukong", 2: "Midjourney", 3: "VQDM"}
    ordered_seen_classes = ["Real"] + SEEN_FAKE_GENERATORS

    all_seen_paths, all_seen_labels = [], []
    for label, class_name in enumerate(ordered_seen_classes):
        folder = folders[class_name]
        images = sorted(os.listdir(folder))
        for file_name in images:
            all_seen_paths.append(os.path.join(folder, file_name))
            all_seen_labels.append(label)

    # --- 5.3 Train/test split within Seen classes ---
    random.seed(42)
    indices = list(range(len(all_seen_paths)))
    random.shuffle(indices)
    n_train = int(len(indices) * TRAIN_TEST_SPLIT)

    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    train_paths = [all_seen_paths[i] for i in train_idx]
    train_labels = [all_seen_labels[i] for i in train_idx]
    test_paths = [all_seen_paths[i] for i in test_idx]
    test_labels = [all_seen_labels[i] for i in test_idx]

    print(f"\n[+] Total Seen images: {len(all_seen_paths)} (train: {len(train_paths)}, test: {len(test_paths)})")

    # --- 5.4 Build path lists for Unseen classes ---
    all_unseen_paths = []
    for class_name in UNSEEN_FAKE_GENERATORS:
        folder = folders[class_name]
        for file_name in sorted(os.listdir(folder)):
            all_unseen_paths.append(os.path.join(folder, file_name))
    unseen_label_placeholder = [-999] * len(all_unseen_paths)  # not used by the classifier

    print(f"[+] Total Unseen images: {len(all_unseen_paths)}")

    # --- 5.5 Initialize pipeline and train ---
    pipeline = AeroBladePipeline(classifier_type=CLASSIFIER_TYPE)

    # CACHE folder
    CACHE_DIR = "features_cache"
    os.makedirs(CACHE_DIR, exist_ok=True)

    pipeline.train(
        train_paths, train_labels, seen_class_names,
        cache_file=os.path.join(CACHE_DIR, "feature_train_seen.npz")
    )

    # --- 5.6 Evaluate on Seen test set (known classes) ---
    print("\n" + "=" * 70)
    print("EVALUATION ON TEST SET - SEEN CLASSES")
    print("=" * 70)
    seen_results = pipeline.evaluate(
        test_paths, test_labels, 
        cache_file=os.path.join(CACHE_DIR, "feature_test_seen.npz")
    )

    accuracy = np.mean(seen_results["y_pred"][seen_results["y_pred"] != -1] ==
                            seen_results["y_true"][seen_results["y_pred"] != -1])
    n_rejected = np.sum(seen_results["y_pred"] == -1)
    print(f"[+] Accuracy (on accepted predictions, threshold-based): {accuracy:.4f}")
    print(f"[+] Seen images rejected as UNKNOWN: {n_rejected}/{len(test_paths)}")

    print("\n[*] Classification report:")
    accepted_mask = seen_results["y_pred"] != -1
    print(classification_report(
        seen_results["y_true"][accepted_mask],
        seen_results["y_pred"][accepted_mask],
        labels=pipeline.known_classes,
        target_names=[seen_class_names[c] for c in pipeline.known_classes],
        zero_division=0
    ))

    # --- 5.7 Evaluate on Unseen images (Open-Set test) ---
    print("\n" + "=" * 70)
    print("OPEN-SET EVALUATION - UNSEEN CLASSES (never seen in training)")
    print("=" * 70)
    unseen_results = pipeline.evaluate(
        all_unseen_paths, unseen_label_placeholder, 
        cache_file=os.path.join(CACHE_DIR, "feature_unseen.npz")
    )

    global_unseen_rejection_rate = np.mean(unseen_results["y_pred"] == -1)
    print(f"[+] Global Rejection Rate on Unseen (threshold-based): {global_unseen_rejection_rate:.4f}")

    unseen_rejection_per_generator = {}
    offset = 0
    for class_name in UNSEEN_FAKE_GENERATORS:
        n_class_images = len(os.listdir(folders[class_name]))
        class_pred = unseen_results["y_pred"][offset: offset + n_class_images]
        unseen_rejection_per_generator[class_name] = np.mean(class_pred == -1)
        offset += n_class_images
        print(f"    {class_name:12} rejection rate: {unseen_rejection_per_generator[class_name]:.4f}")

    # --- 5.8 PAPER METRICS COMPUTATION ---
    print("\n" + "=" * 70)
    print("PAPER METRICS COMPUTATION")
    print("=" * 70)
    
    RESULTS_DIR = "results"
    os.makedirs(RESULTS_DIR, exist_ok=True)

    compute_paper_metrics(
        seen_results, unseen_results, pipeline, 
        model_name="Ours (Hybrid)", output_dir=RESULTS_DIR
    )

    # --- 5.9 Generate plots ---
    print("\n" + "=" * 70)
    print("PLOT GENERATION")
    print("=" * 70)

    plot_confusion_matrix(
        seen_results["y_true"], seen_results["y_pred"],
        seen_class_names, pipeline.known_classes,
        save_path=os.path.join(RESULTS_DIR, f"split1_confusion_matrix_{CLASSIFIER_TYPE}.png")
    )

    plot_roc_curves(
        seen_results["y_true"], seen_results["probs"],
        pipeline.known_classes, seen_class_names,
        save_path=os.path.join(RESULTS_DIR, f"split1_roc_curves_{CLASSIFIER_TYPE}.png")
    )

    seen_rejection_per_class = {}
    for c in pipeline.known_classes:
        mask = seen_results["y_true"] == c
        seen_rejection_per_class[seen_class_names[c]] = np.mean(seen_results["y_pred"][mask] == -1)

    plot_rejection_rates(
        seen_rejection_per_class, unseen_rejection_per_generator,
        save_path=os.path.join(RESULTS_DIR, f"split1_rejection_rates_{CLASSIFIER_TYPE}.png")
    )

    seen_conf_per_class = {}
    for c in pipeline.known_classes:
        mask = seen_results["y_true"] == c
        seen_conf_per_class[seen_class_names[c]] = seen_results["confidence"][mask]

    plot_confidence_histogram(
        seen_conf_per_class, unseen_results["confidence"],
        save_path=os.path.join(RESULTS_DIR, f"split1_confidence_histogram_{CLASSIFIER_TYPE}.png")
    )

    print(f"\n[+] Done. All plots and metrics saved in the '{RESULTS_DIR}' directory.")