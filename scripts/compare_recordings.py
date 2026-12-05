"""Local UI for comparing a reference and a microphone mix over the selected recordings."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

from band_balance_templates import SR, TemplateBank, load_mono
from scripts.check_candidates import LABELS, band_levels, compare_audio, level_db


def compare_files(reference, recording, templates, fingerprints):
    bank = TemplateBank.load(templates)
    fps = json.loads(Path(fingerprints).read_text(encoding="utf-8"))
    if "drums" not in bank.names or set(fps) != set(bank.names) - {"drums"}:
        raise ValueError("같은 악기 구성으로 만든 템플릿과 대역 지문을 선택하세요.")
    good, measured = (load_mono(path) for path in (reference, recording))
    if min(len(good), len(measured)) < SR or min(level_db(good), level_db(measured)) < -80:
        raise ValueError("비교할 수 있는 연주가 1초 이상 담긴 두 파일을 선택하세요.")
    f, times = bank.features_for_audio(good, SR)
    bank = replace(bank, ref_features=f, ref_times=times, ref_duration=len(good) / SR)
    return compare_audio(measured, level_db(good), band_levels(good), fps, bank)


def show_row(row):
    def label(name):
        return LABELS.get(name, name)

    def metrics(values, unit):
        return "    ".join(f"{label(n)} {v:+.2f}{unit}" for n, v in values.items())

    n = row["nnls"]
    candidates = ", ".join(label(k) for k in row["candidates"]) or "없음"
    choice = label(row["selected"]) if row["selected"] else "선택 없음"
    return "\n\n".join([
        f"{row['decision']}   ·   {choice}",
        f"전체 RMS 차이   {row['rms_delta_db']:+.2f} dB",
        "STFT 대역별 변화\n" + metrics(row["stft_delta_db"], " dB"),
        "대역 지문 유사도\n" + metrics(row["similarity"], "") + "\n후보   " + candidates,
        "NNLS 상대 변화\n" + metrics(n["relative_db"], " dB"),
        f"NNLS 독립 판정   {n['status']}   {label(n['instrument']) if n.get('instrument') else ''}"
        f"\n근사 오차   기준 {n['reference_residual']:.3f}   실제 {n['fit_residual']:.3f}",
    ])


def main():
    import tkinter as tk
    from tkinter import filedialog, ttk
    root = tk.Tk()
    root.title("합주 음원 비교")
    frame = ttk.Frame(root, padding=18)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(1, weight=1)
    ttk.Label(frame, text="같은 편성의 연주 구간을 담은 두 파일을 선택하세요. 파일 전체의 대표값을 비교합니다.").grid(
        row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))
    project_dir = Path(__file__).resolve().parents[1]
    reference_dir = project_dir / "reference"
    files = []
    for i, (label, default, patterns) in enumerate([
        ("기준 음원", reference_dir / "reference_mix.wav", "*.wav *.flac *.mp3"),
        ("실제 합주", project_dir / "samples/broken_take.mp3", "*.wav *.flac *.mp3"),
        ("NNLS 템플릿", reference_dir / "band_templates.npz", "*.npz"),
        ("대역 지문", reference_dir / "band_fingerprints.json", "*.json"),
    ], start=1):
        var = tk.StringVar(value=str(default) if default and default.is_file() else "")
        files.append(var)
        ttk.Label(frame, text=label).grid(row=i, column=0, sticky="w", padx=(0, 8))
        ttk.Entry(frame, textvariable=var, width=58).grid(row=i, column=1, sticky="ew", pady=3)
        def browse(v=var, p=patterns):
            chosen = filedialog.askopenfilename(filetypes=[("지원 파일", p), ("모든 파일", "*")])
            if chosen:
                v.set(chosen)
        ttk.Button(frame, text="선택", command=browse).grid(row=i, column=2, padx=(6, 0))

    report = tk.Text(frame, height=23, width=80, wrap="word", state="disabled")
    report.grid(row=6, column=0, columnspan=3, sticky="nsew")
    frame.rowconfigure(6, weight=1)
    pool = ThreadPoolExecutor(max_workers=1)

    def display(value):
        report.configure(state="normal")
        report.delete("1.0", "end")
        report.insert("1.0", value)
        report.configure(state="disabled")

    def run():
        paths = [var.get() for var in files]
        if not all(Path(s).is_file() for s in paths):
            display("기준 음원, 실제 합주, 템플릿, 대역 지문 파일을 모두 선택하세요.")
            return
        button.configure(state="disabled")
        display("두 음원을 비교하고 있습니다.")
        task = pool.submit(compare_files, *paths)
        def poll():
            if not task.done():
                root.after(120, poll)
                return
            try:
                display(show_row(task.result()))
            except Exception as exc:
                display(f"분석할 수 없습니다. {exc}")
            button.configure(state="normal")
        poll()
    button = ttk.Button(frame, text="비교 실행", command=run)
    button.grid(row=5, column=0, columnspan=3, pady=10, sticky="w")
    try:
        root.mainloop()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
