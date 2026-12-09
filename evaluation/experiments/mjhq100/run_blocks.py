from pathlib import Path
import json
import os
import sys
import time
import signal
import subprocess


ROOT = Path(
    os.environ.get("HART_BLOCK_OUTPUT", "evaluation-results/mjhq100-b1-blocks")
).resolve()
MANIFEST = Path("evaluation/prompts/mjhq-eval100.jsonl")
REFERENCES = Path(
    os.environ.get("MJHQ_REFERENCE_DIR", "samples/mjhq-eval100-inputs/references")
)
rows = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
modes = ("baseline", "finalist")


def receipt(mode, index):
    return ROOT / "records" / f"{mode}-{index:05}.json"


def save_json(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2))
    tmp.replace(path)


def worker(mode, start):
    import torch
    from evaluation.runner import generate, load_models, sampled_driver_memory
    from evaluation.quality import save_quality_image
    from hart.sampling import configure_mps_model

    device = torch.device("mps")
    models = load_models(
        "checkpoints/hart-0.7b-1024px/llm",
        "checkpoints/Qwen2-VL-1.5B-Instruct",
        device,
        torch.float16,
        False,
    )
    configure_mps_model(
        models[0],
        torch.float16,
        "fused-rope" if mode == "finalist" else "baseline",
        fused_rmsnorm=mode == "finalist",
    )

    def infer(i):
        return generate(
            *models,
            [rows[i]["prompt"]],
            rows[i]["seed"],
            device,
            torch.float16,
            300,
            4.5,
            False,
        )

    for i in (start, start + 1):
        infer(i)
    for i in range(start, start + 10):
        dest = ROOT / mode / f"{i:05}.png"
        if receipt(mode, i).is_file() and dest.is_file():
            continue
        with sampled_driver_memory(models[0]) as peaks:
            image, timing = infer(i)
        tmp = dest.with_suffix(".tmp.png")
        save_quality_image(image[0], tmp)
        tmp.replace(dest)
        del image
        save_json(
            receipt(mode, i),
            dict(
                mode=mode,
                index=i,
                id=rows[i]["id"],
                seed=rows[i]["seed"],
                category=rows[i]["category"],
                timings=timing,
                peak_driver_bytes=max(peaks.values()),
                timestamp=time.time(),
            ),
        )


def quality(mode):
    from evaluation.quality import score_images

    path = ROOT / f"quality-{mode}.json"
    quality_scores = score_images(
        rows, ROOT / mode, "checkpoints/clip-vit-base-patch32", REFERENCES
    )
    save_json(path, quality_scores)


def mac_conditions():
    def out(*args):
        return subprocess.check_output(args, text=True, timeout=3).strip()

    power = out("pmset", "-g", "batt").splitlines()[0]
    if not any(source in power for source in ("'AC Power'", "'Battery Power'")):
        raise ValueError(power)
    return (
        "'AC Power'" in power,
        int(
            out(
                "osascript",
                "-l",
                "JavaScript",
                "-e",
                'ObjC.import("Foundation"); Number($.NSProcessInfo.processInfo.thermalState)',
            )
        ),
        int(out("sysctl", "-n", "kern.memorystatus_vm_pressure_level")),
    )


def supervise():
    expected = {row["id"] for row in rows}
    actual = {p.stem for p in REFERENCES.iterdir() if p.is_file()}
    if (
        len(rows) != 100
        or len(expected) != 100
        or expected != actual
        or len(list(REFERENCES.iterdir())) != 100
    ):
        raise SystemExit(
            "Point MJHQ_REFERENCE_DIR at a folder containing only the 100 matching reference images"
        )
    for subdir in (*modes, "records"):
        (ROOT / subdir).mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        PYTHONPATH=os.getcwd(),
        HF_HUB_OFFLINE="1",
        VECLIB_MAXIMUM_THREADS="2",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
    )
    jobs = [
        (mode, i)
        for i in range(0, 100, 10)
        for mode in (modes if i % 20 == 0 else modes[::-1])
    ] + [(mode, None) for mode in modes]

    def count(mode, start):
        if start is None:
            return int((ROOT / f"quality-{mode}.json").exists())
        return sum(
            receipt(mode, i).exists() and (ROOT / mode / f"{i:05}.png").exists()
            for i in range(start, start + 10)
        )

    with (ROOT / "conditions.jsonl").open("a", buffering=1) as log, (
        ROOT / "workers.log"
    ).open("a", buffering=1) as out:

        def sample(phase):
            ac, temp, mem = mac_conditions()
            print(
                json.dumps(
                    dict(
                        time=time.time(), phase=phase, ac=ac, thermal=temp, pressure=mem
                    )
                ),
                file=log,
            )
            if not ac or temp not in (0, 1) or mem not in (1, 2):
                raise SystemExit(f"Stopped: power={ac}, thermal={temp}, pressure={mem}")
            return temp, mem

        cool = 0
        for mode, start in jobs:
            target = 1 if start is None else 10
            stalls = 0
            while (before := count(mode, start)) < target:
                healthy = None
                while True:
                    state = sample("cooldown")
                    now = time.monotonic()
                    healthy = (healthy or now) if state == (0, 1) else None
                    if healthy is not None and now - healthy >= cool:
                        break
                    time.sleep(5)
                task = [mode, str(start)] if start is not None else ["quality", mode]
                print("starting", task, "completed", before, flush=True)
                proc = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), *task],
                    env=env,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                warning = None
                paused = False
                try:
                    while proc.poll() is None:
                        temp, mem = sample(" ".join(task))
                        now = time.monotonic()
                        warning = (warning or now) if mem == 2 else None
                        if temp == 1 or (warning is not None and now - warning >= 120):
                            paused = True
                            break
                        time.sleep(5)
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(5)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                after = count(mode, start)
                print(
                    "saved",
                    mode,
                    start,
                    after,
                    "of",
                    target,
                    "resource pause" if paused else "finished",
                    flush=True,
                )
                if not paused and (proc.returncode or after != target):
                    raise SystemExit("Worker failure")
                stalls = stalls + 1 if paused and after == before else 0
                if stalls >= 2:
                    raise SystemExit("Repeated pauses without forward progress")
                cool = 300 if paused else 60
        print("Complete", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        supervise()
    elif sys.argv[1] == "quality":
        quality(sys.argv[2])
    else:
        worker(sys.argv[1], int(sys.argv[2]))
