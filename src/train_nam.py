"""Train NAM A2 captures of the study's own conventional chains (the "matched" neural twins).

    python src/train_nam.py high clean crunch
Uses NAM's official trainer, its default A2 (packed WaveNet) config and its official input signal.
"""
import sys, json, time, pathlib
from nam.train import core

ROOT = pathlib.Path(__file__).resolve().parents[1]
EPOCHS = 60

for name in sys.argv[1:]:
    out = ROOT / "data" / "nam_models"; out.mkdir(parents=True, exist_ok=True)
    tmp = ROOT / "data" / "nam_train" / name; tmp.mkdir(parents=True, exist_ok=True)
    t = time.time()
    r = core.train(str(ROOT / "data/nam_input/input.wav"), str(ROOT / f"data/nam_input/target_{name}.wav"), str(tmp),
                   epochs=EPOCHS, threshold_esr=0.005, silent=True, save_plot=False, local=True, modelname=name)
    r.model.net.export(out, basename=f"matched_{name}")
    esr = r.metadata.validation_esr
    (out / f"matched_{name}.json").write_text(json.dumps({"epochs": EPOCHS, "validation_esr": esr, "seconds": time.time() - t}))
    print(f"TRAINED {name} ESR={esr} in {time.time()-t:.0f}s", flush=True)
