import argparse
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dl_utils import DL_NAMES, DLClassifier, mobilenet_embeddings, tf_available
from glcm_utils import build_dataset, build_model

BASE = Path(__file__).resolve().parent  # folder tempat train.py

ML_ALGOS = ["svm", "rf"]  
ALGO_NAMES = {"svm": "SVM", "rf": "Random Forest", **DL_NAMES}
ALGO_TYPE = {"svm": "Machine Learning", "rf": "Machine Learning",
             "cnn": "Deep Learning", "mobilenet": "Deep Learning"}
ALGO_INPUT = {"svm": "Fitur GLCM (72)", "rf": "Fitur GLCM (72)",
              "cnn": "Piksel 128x128", "mobilenet": "Embedding MobileNetV2 (1280)"}
SUM_COLS = ["Precision", "Recall", "F1-Score", "Akurasi", "Waktu Latih (s)", "Waktu Prediksi (s)"]


def pick_zip() -> Path:
    zips = sorted(BASE.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not zips:
        raise SystemExit(f"ERROR: tidak ada file .zip di folder:\n  {BASE}\n"
                         "Taruh zip dataset di folder itu lalu jalankan lagi.")
    if len(zips) == 1:
        return zips[0]
    print("Ditemukan beberapa file zip:")
    for i, z in enumerate(zips, 1):
        print(f"  {i}. {z.name}")
    while True:
        choice = input(f"Pilih nomor (1-{len(zips)}): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(zips):
            return zips[int(choice) - 1]


def find_annotations() -> list:
    return sorted(p for p in BASE.glob("*.txt") if "annot" in p.name.lower())


def make_estimator(key, cnn_epochs, head_epochs):
    if key in ML_ALGOS:
        return build_model(key, proba=False)
    if key == "cnn":
        return DLClassifier("cnn", epochs=cnn_epochs)
    return DLClassifier("head", epochs=head_epochs)  


def metrics(y_true, y_pred) -> dict:
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"Precision": pr * 100, "Recall": rc * 100, "F1-Score": f1 * 100,
            "Akurasi": accuracy_score(y_true, y_pred) * 100}


def fit_predict_timed(est, Xa, ya, Xb, overhead, n_a, n_b):
    """Latih di (Xa, ya), prediksi Xb. Waktu mencakup ekstraksi fitur
    (GLCM / embedding MobileNetV2) sebesar overhead per gambar, agar perbandingan adil."""
    t0 = time.perf_counter()
    est.fit(Xa, ya)
    t_fit = time.perf_counter() - t0 + overhead * n_a
    t0 = time.perf_counter()
    pred = est.predict(Xb)
    t_pred = time.perf_counter() - t0 + overhead * n_b
    return pred, t_fit, t_pred


def save_confusion_matrices(y_true, test_pred, labels, out_dir):
    """Cetak + simpan confusion matrix data uji untuk SETIAP algoritma.
    Output per algoritma: cm_<algoritma>.png dan cm_<algoritma>.csv,
    plus satu gambar gabungan cm_semua_algoritma.png."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(confusion matrix gambar dilewati: python -m pip install matplotlib)")
        plt = None

    labels = list(labels)
    n = len(labels)

    def draw(ax, cm, title):
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
        thr = cm.max() / 2.0
        for i in range(n):
            for j in range(n):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > thr else "black")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=60, ha="right", rotation_mode="anchor", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Sebenarnya")
        ax.set_title(title)

    cms = {}
    for key, pred_k in test_pred.items():
        name = ALGO_NAMES[key]
        cm = confusion_matrix(y_true, pred_k, labels=labels)
        cms[key] = cm
        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        df_cm = pd.DataFrame(cm, index=labels, columns=labels)
        print(f"\nConfusion matrix {name} (baris = sebenarnya, kolom = prediksi)")
        print(df_cm.to_string())
        df_cm.to_csv(BASE / f"cm_{slug}.csv")
        if plt is not None:
            with plt.rc_context({"font.family": "serif"}):
                side = max(4.0, 0.6 * n + 2.0)
                fig, ax = plt.subplots(figsize=(side, side))
                draw(ax, cm, name)
                fig.tight_layout()
                fig.savefig(BASE / f"cm_{slug}.png", dpi=300)
                plt.close(fig)

    if plt is not None and cms:
        with plt.rc_context({"font.family": "serif"}):
            cols = 2 if len(cms) > 1 else 1
            rows_n = int(np.ceil(len(cms) / cols))
            side = max(4.0, 0.6 * n + 2.0)
            fig, axes = plt.subplots(rows_n, cols, figsize=(side * cols, side * rows_n), squeeze=False)
            for ax in axes.ravel():
                ax.axis("off")
            for ax, (key, cm) in zip(axes.ravel(), cms.items()):
                ax.axis("on")
                draw(ax, cm, ALGO_NAMES[key])
            fig.tight_layout()
            fig.savefig(BASE / "cm_semua_algoritma.png", dpi=300)
            plt.close(fig)
        print("\nGrafik confusion matrix: cm_<algoritma>.png & cm_semua_algoritma.png")


def cross_validate_all(inputs, overhead, y, groups, tr, algos, k, cnn_epochs, head_epochs):
    """k-fold CV pada DATA LATIH saja, dikelompokkan per gambar, dengan fold yang SAMA untuk
    semua algoritma (perbandingan adil). Metrik = macro-average, dalam persen."""
    ysub, gsub = y[tr], groups[tr]
    k = max(2, min(k, min(Counter(ysub).values())))
    folds = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42)
                 .split(np.zeros(len(tr)), ysub, gsub))
    per_algo, summary = {}, []
    for key in algos:
        name = ALGO_NAMES[key]
        print(f"\n[{name}] {k}-fold cross validation...", flush=True)
        rows = []
        for i, (a, b) in enumerate(folds, 1):
            ia, ib = tr[a], tr[b]
            est = make_estimator(key, cnn_epochs, head_epochs)
            pred, t_fit, t_pred = fit_predict_timed(est, inputs[key][ia], y[ia], inputs[key][ib],
                                                    overhead[key], len(ia), len(ib))
            m = metrics(y[ib], pred)
            rows.append({"Eksperimen ke": i, **m, "Waktu Latih (s)": t_fit,
                         "Waktu Prediksi (s)": t_pred, "Waktu Komputasi (s)": t_fit + t_pred})
            print(f"   fold {i}/{k}: akurasi {m['Akurasi']:.2f}%  ({t_fit + t_pred:.1f} dtk)", flush=True)
        df = pd.DataFrame(rows)
        mean = df.drop(columns="Eksperimen ke").mean()
        std_acc = float(df["Akurasi"].std(ddof=0))
        df = pd.concat([df, pd.DataFrame([{"Eksperimen ke": "Rata-rata", **mean}])], ignore_index=True)
        per_algo[name] = df
        summary.append({"Jenis": ALGO_TYPE[key], "Algoritma": name,
                        **{c: float(mean[c]) for c in SUM_COLS}, "Std Akurasi": std_acc, "kode": key})
    return per_algo, pd.DataFrame(summary), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="(opsional) path zip; default: cari otomatis di folder ini")
    ap.add_argument("--ann", nargs="*", help="(opsional) file anotasi; default: cari otomatis")
    ap.add_argument("--classes", nargs="*", help="(opsional) pakai kelas tertentu saja, "
                    'mis. --classes COVID Normal "Viral Pneumonia"')
    ap.add_argument("--use-folder-split", action="store_true",
                    help="pakai pembagian bawaan dataset: folder train(+val) = latih, folder test = uji "
                         "(jika dipakai, --test-size diabaikan)")
    ap.add_argument("--algo", choices=ML_ALGOS, default="svm",
                    help="algoritma ML yang dipakai aplikasi secara default (keduanya tetap disimpan)")
    ap.add_argument("--dl", nargs="*", choices=list(DL_NAMES), default=list(DL_NAMES),
                    help="model deep learning pembanding (default: cnn mobilenet)")
    ap.add_argument("--no-dl", action="store_true", help="lewati deep learning (hanya SVM & Random Forest)")
    ap.add_argument("--cnn-epochs", type=int, default=15, help="epoch CNN (default 15)")
    ap.add_argument("--head-epochs", type=int, default=30, help="epoch kepala MobileNetV2 (default 30)")
    ap.add_argument("--mobilenet-weights", choices=["imagenet", "none"], default="imagenet",
                    help="'none' = bobot acak (hanya untuk uji tanpa internet)")
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--cv", type=int, default=5, help="jumlah fold cross validation (default 5; 0 = lewati)")
    ap.add_argument("--max-per-class", type=int, default=300)
    args = ap.parse_args()

    # deep learning butuh TensorFlow
    dl_keys = [] if args.no_dl else list(args.dl)
    if dl_keys and not tf_available():
        print("WARNING: TensorFlow belum ada, bagian deep learning kelewatan.\n"
              "            Install:  python -m pip install tensorflow\n"
              "            (butuh Python 3.9-3.13; lalu jalankan ulang)\n")
        dl_keys = []

    zip_path = Path(args.zip) if args.zip else pick_zip()
    ann_paths = [Path(p) for p in args.ann] if args.ann is not None else find_annotations()

    print(f"Dataset  : {zip_path.name}")
    if args.classes:
        print(f"Kelas    : {', '.join(args.classes)}")
    print(f"Anotasi  : {', '.join(p.name for p in ann_paths) if ann_paths else '(tidak ada - label dari nama folder)'}")
    print("Algoritma: " + ", ".join(ALGO_NAMES[k] for k in ML_ALGOS + dl_keys))

    ann_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore")
                         for p in ann_paths) or None

    def show(i, n):
        if i % 50 == 0 or i == n:
            print(f"  ekstraksi GLCM {i}/{n}", end="\r", flush=True)

    print("Membaca dataset & ekstraksi fitur GLCM")
    caps = None
    if args.use_folder_split:  
        ratio = 0.3 / 0.7
        caps = {"train": args.max_per_class, "val": args.max_per_class,
                "test": max(1, round(args.max_per_class * ratio))}
    X, y, groups, splits, images, t_glcm = build_dataset(
        zip_path, ann_text, args.max_per_class, show, classes=args.classes,
        split_caps=caps, keep_images=bool(dl_keys))
    print()

    labels, counts = np.unique(y, return_counts=True) if len(y) else ([], [])
    keep = set(labels[counts >= 2]) if len(y) else set()
    if len(keep) < 2:
        raise SystemExit(
            "ERROR: kurang dari 2 kelas terdeteksi.\n"
            "- Zip harus berisi satu folder per kelas (Normal/, Tuberculosis/, ...), ATAU\n"
            "- zip hanya berisi foto + sertakan file anotasi .txt (nama mengandung 'annot') di folder ini.")
    mask = np.array([lab in keep for lab in y])
    X, y, groups, splits = X[mask], y[mask], groups[mask], splits[mask]
    if images is not None:
        images = images[mask]
    print(f"{len(X)} sampel, {len(keep)} kelas: {sorted(map(str, keep))}")

    if args.use_folder_split:
        tr = np.where(np.isin(splits, ["train", "val"]))[0]
        te = np.where(splits == "test")[0]
        if len(tr) == 0 or len(te) == 0:
            raise SystemExit("ERROR: folder train/test tidak ditemukan di zip, "
                             "jalankan tanpa --use-folder-split.")
        print(f"Pembagian bawaan dataset: latih={len(tr)}, uji={len(te)}")
    else:
        gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=42)
        tr, te = next(gss.split(X, y, groups))
        print(f"Pembagian acak {int((1 - args.test_size) * 100)}/{int(args.test_size * 100)}: "
              f"latih={len(tr)}, uji={len(te)}")

    # model ML + evaluasi pada data uji
    models, test_res, test_pred = {}, {}, {}
    for key in ML_ALGOS:
        print(f"Melatih model ({ALGO_NAMES[key]})...")
        m = build_model(key)
        m.fit(X[tr], y[tr])
        models[key] = m
        p_te = m.predict(X[te])
        test_pred[key] = p_te
        test_res[key] = metrics(y[te], p_te)
    model = models[args.algo]  # model utama untuk laporan & aplikasi
    pred = model.predict(X[te])
    acc = test_res[args.algo]["Akurasi"] / 100
    print("\nAkurasi data uji: " + " | ".join(f"{ALGO_NAMES[k]} {test_res[k]['Akurasi']:.2f}%" for k in ML_ALGOS))
    print(f"(laporan di bawah untuk {ALGO_NAMES[args.algo]})\n")
    print(classification_report(y[te], pred, zero_division=0))

    # detektor "bukan rontgen": pola GLCM yang jauh dari data latih dianggap asing.
    gss_ood = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    fit_i, cal_i = next(gss_ood.split(X[tr], groups=groups[tr]))
    ood = make_pipeline(StandardScaler(), IsolationForest(n_estimators=300, random_state=42))
    ood.fit(X[tr][fit_i])
    ood_thr = float(np.percentile(ood.decision_function(X[tr][cal_i]), 1))
    print(f"Detektor gambar non-rontgen siap (ambang skor = {ood_thr:.4f})")

    # siapkan input tiap algoritma
    inputs = {"svm": X, "rf": X}
    overhead = {"svm": t_glcm, "rf": t_glcm} 
    if "cnn" in dl_keys:
        inputs["cnn"], overhead["cnn"] = images, 0.0
    if "mobilenet" in dl_keys:
        print("\nEkstraksi fitur MobileNetV2 (pertama kali menginstall bobot ImageNet)", flush=True)
        weights = None if args.mobilenet_weights == "none" else "imagenet"
        inputs["mobilenet"], overhead["mobilenet"] = mobilenet_embeddings(images, weights)

    # evaluasi deep learning pada data uji
    for key in dl_keys:
        print(f"Melatih {ALGO_NAMES[key]} pada seluruh data latih", flush=True)
        est = make_estimator(key, args.cnn_epochs, args.head_epochs)
        p, _, _ = fit_predict_timed(est, inputs[key][tr], y[tr], inputs[key][te],
                                    overhead[key], len(tr), len(te))
        test_res[key] = metrics(y[te], p)
        test_pred[key] = p
        print(f"   {ALGO_NAMES[key]}: akurasi uji {test_res[key]['Akurasi']:.2f}%")

    # confusion matrix data uji untuk SETIAP algoritma (SVM, RF, CNN, MobileNetV2)
    save_confusion_matrices(y[te], test_pred, np.unique(y), BASE)

    # cross validation semua algoritma 
    algos = ML_ALGOS + dl_keys
    cv_summary, best, summ, per_algo, k_used = None, None, None, None, 0
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    if args.cv >= 2:
        if dl_keys:
            print("\n(Deep learning dijalankan di CPU dan bisa memakan beberapa menit peralgoritma. "
                  "Turunkan --max-per-class atau --cnn-epochs untuk percepat.)")
        print(f"\nPerbandingan algoritma ({args.cv}-fold CV pada data latih, {len(tr)} sampel)")
        per_algo, summ, k_used = cross_validate_all(inputs, overhead, y, groups, tr, algos,
                                                    args.cv, args.cnn_epochs, args.head_epochs)
        for name, df in per_algo.items():
            print(f"\nHasil Eksperimen Algoritma {name}")
            show_df = df.drop(columns="Waktu Komputasi (s)").round(4)
            print(show_df.to_string(index=False))
            df.round(4).to_csv(BASE / f"cv_{name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.csv",
                               index=False)

        # tabel perbandingan per eksperimen
        print(f"\nPerbandingan per eksperimen ({k_used}-fold CV)")
        names = list(per_algo)
        cmp_rows = []
        for i in range(len(per_algo[names[0]])):
            row = {"Eksperimen ke": per_algo[names[0]].iloc[i]["Eksperimen ke"]}
            for n in names:
                row[f"Akurasi {n} (%)"] = per_algo[n].iloc[i]["Akurasi"]
            cmp_rows.append(row)
        cmp = pd.DataFrame(cmp_rows)
        print(cmp.round(2).to_string(index=False))
        cmp.round(4).to_csv(BASE / "cv_perbandingan_per_fold.csv", index=False)

        ranked = summ.sort_values(["F1-Score", "Akurasi"], ascending=False)
        best = ranked.iloc[0]["Algoritma"]
        cv_summary = summ.drop(columns=["kode", "Std Akurasi"]).round(4).to_dict("records")
        summ.drop(columns="kode").round(4).to_csv(BASE / "cv_summary.csv", index=False)

    # tabel perbandingan ML vs Deep Learning 
    rows = []
    for key in algos:
        r = {"Jenis": ALGO_TYPE[key], "Algoritma": ALGO_NAMES[key], "Input": ALGO_INPUT[key]}
        if summ is not None:
            s = summ[summ["kode"] == key].iloc[0]
            r.update({"Akurasi CV (%)": s["Akurasi"], "Std Akurasi": s["Std Akurasi"],
                      "F1 CV (%)": s["F1-Score"], "Precision CV (%)": s["Precision"],
                      "Recall CV (%)": s["Recall"], "Waktu Latih (s)": s["Waktu Latih (s)"],
                      "Waktu Prediksi (s)": s["Waktu Prediksi (s)"]})
        r.update({"Akurasi Uji (%)": test_res[key]["Akurasi"], "F1 Uji (%)": test_res[key]["F1-Score"]})
        rows.append(r)
    comp = pd.DataFrame(rows)
    sort_col = "F1 CV (%)" if summ is not None else "F1 Uji (%)"
    comp = comp.sort_values(sort_col, ascending=False).reset_index(drop=True)
    view = comp.copy()
    view["Peringkat"] = range(1, len(view) + 1)
    view.insert(0, "Peringkat", view.pop("Peringkat"))
    print("\nTABEL PERBANDINGAN: Machine Learning (SVM, Random Forest) vs Deep Learning")
    print(view.round(2).to_string(index=False))
    comp.round(4).to_csv(BASE / "perbandingan_ml_vs_dl.csv", index=False)

    acc_col = "Akurasi CV (%)" if summ is not None else "Akurasi Uji (%)"
    best_ml = comp[comp["Jenis"] == "Machine Learning"].iloc[0]
    kalimat = (f"Algoritma Machine Learning terbaik adalah {best_ml['Algoritma']} "
               f"(akurasi {best_ml[acc_col]:.2f}%, F1-Score {best_ml[sort_col]:.2f}%)")
    dl_rows = comp[comp["Jenis"] == "Deep Learning"]
    if len(dl_rows):
        best_dl = dl_rows.iloc[0]
        diff = best_dl[acc_col] - best_ml[acc_col]
        arah = "lebih tinggi" if diff > 0 else "lebih rendah"
        kalimat += (f", sedangkan Deep Learning terbaik adalah {best_dl['Algoritma']} "
                    f"(akurasi {best_dl[acc_col]:.2f}%, F1-Score {best_dl[sort_col]:.2f}%). "
                    f"Deep Learning {arah} {abs(diff):.2f} poin akurasi dibanding Machine Learning")
        if summ is not None:
            kalimat += (f"; waktu latih rata-rata per fold {best_dl['Waktu Latih (s)']:.2f} dtk "
                        f"({best_dl['Algoritma']}) vs {best_ml['Waktu Latih (s)']:.2f} dtk "
                        f"({best_ml['Algoritma']})")
            if abs(diff) < max(best_dl["Std Akurasi"], best_ml["Std Akurasi"]):
                kalimat += ". Selisih ini lebih kecil dari simpangan antar-fold, jadi belum tentu bermakna"
    kalimat += "."
    print(f"\nAlgoritma terbaik keseluruhan: {comp.iloc[0]['Algoritma']} ({comp.iloc[0]['Jenis']})")
   
    # simpan model & laporan 
    out = BASE / "model_glcm.joblib"
    joblib.dump({"model": model, "models": models, "classes": list(model.classes_),
                 "algo": args.algo, "acc": acc, "n_samples": len(X),
                 "ood": {"model": ood, "threshold": ood_thr},
                 "cv_summary": cv_summary, "cv_best": best, "cv_k": k_used}, out)

    rep = pd.DataFrame(classification_report(y[te], pred, output_dict=True, zero_division=0)).T
    rep.to_csv(BASE / "classification_report.csv")
    cm = confusion_matrix(y[te], pred, labels=model.classes_)
    pd.DataFrame(cm, index=model.classes_, columns=model.classes_).to_csv(BASE / "confusion_matrix.csv")

    try:  
        with pd.ExcelWriter(BASE / "hasil_perbandingan.xlsx", engine="openpyxl") as xw:
            comp.round(4).to_excel(xw, sheet_name="Perbandingan", index=False)
            if per_algo:
                for name, df in per_algo.items():
                    df.round(4).to_excel(xw, sheet_name=name.split(" (")[0][:31], index=False)
            pd.DataFrame({"Draf kesimpulan": [kalimat]}).to_excel(xw, sheet_name="Kesimpulan", index=False)
        print("Excel: hasil_perbandingan.xlsx")
    except ImportError:
        print("(Excel dilewati: python -m pip install openpyxl)")
    try:  # grafik
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        order = comp.sort_values(acc_col, ascending=False)

        colors = [
            "#2563EB" if j == "Machine Learning" else "#DC2626"
            for j in order["Jenis"]
        ]

        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.bar(
            order["Algoritma"],
            order[acc_col],
            color=colors,
            width=0.6
        )

        ax.set_xlabel("Algoritma")
        ax.set_ylabel(acc_col)
        ax.set_title("Machine Learning vs Deep Learning")
        ax.set_ylim(0, 100)
        ax.bar_label(bars, fmt="%.2f%%", padding=5)
        legend_items = []
        if (order["Jenis"] == "Machine Learning").any():
            legend_items.append(Patch(facecolor="#2563EB", label="Machine Learning"))
        if (order["Jenis"] == "Deep Learning").any():
            legend_items.append(Patch(facecolor="#DC2626", label="Deep Learning"))
        ax.legend(handles=legend_items, loc="upper right", fontsize=9,
                  handlelength=1.0, handleheight=1.0, borderpad=0.7, labelspacing=0.6)
        fig.tight_layout()
        fig.savefig(BASE / "perbandingan_ml_vs_dl.png", dpi=300)
        plt.close(fig)
        print("Grafik: perbandingan_ml_vs_dl.png")

    except ImportError:
        print("(grafik dilewati: python -m pip install matplotlib)")

if __name__ == "__main__":
    main()