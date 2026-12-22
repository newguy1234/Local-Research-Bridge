"""i086-i090: CV without model file, precise held-out hiding, GPU crash
diagnosis before retry, past-round stall counting, stuck summary.
Run: python tests/test_i086_i090.py  (no GPU, no network: fakes injected)"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import goals, integrity

N = [0]
def check(name, cond):
    N[0] += 1
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name

# ---------- i087 precise held-out hiding (provenance, not value)
R = integrity.redact_heldout
check("i087 61.3% bare hidden", "61.3" not in R("best so far 61.3%", [0.613]))
check("i087 0.6130 bare hidden", "0.6130" not in R("best so far 0.6130", [0.613]))
check("i087 genuine CV 0.6130 kept", "0.6130" in R("5-fold CV balanced accuracy 0.6130", [0.613]))
check("i087 CV percent kept", "61.3%" in R("CV: 61.3%", [0.613]))
check("i087 OOF kept", "0.6130" in R("OOF balanced accuracy 0.6130", [0.613]))
check("i087 fold kept", "0.6130" in R("fold 2: balanced accuracy 0.6130", [0.613]))
check("i087 best-file path kept", "model_cv0.6130_job.py" in R("best file model_cv0.6130_job.py", [0.613]))
check("i087 labelled held-out hidden", "0.6130" not in R("held-out balanced accuracy 0.6130", []))
check("i087 labelled percent hidden", "61.3" not in R("held-out score is 61.3 percent", []))
check("i087 reverse form hidden", "61.3" not in R("61.3% on held-out", []))
check("i087 target kept", "0.90" in R("held-out balanced accuracy above 0.90", [0.613]))
s = R("CV 0.6130; held-out 0.6130", [0.613])
check("i087 same value, CV kept + held-out hidden", "0.6130" in s and s.count("hidden") == 1)
check("i087 CV mention does not shield held-out",
      "0.6130" not in R("CV was run; held-out 0.6130", [0.613]))
check("i087 unrelated numbers untouched", R("CV 0.5800, lr 0.001", [0.613]) == "CV 0.5800, lr 0.001")
g = {"status": "running", "score_log": [{"score": 0.613}], "cv_log": [{"cv": 0.613}]}
check("i087 worker_text keeps CV, hides held-out",
      goals.worker_text(g, "CV 0.6130 vs held-out 61.3%").startswith("CV 0.6130")
      and "61.3" not in goals.worker_text(g, "CV 0.6130 vs held-out 61.3%"))

# ---------- i086 CV recorded without a model file
check("i086 extract 5-fold", goals.extract_cv("5-fold CV balanced accuracy 0.6123") == 0.6123)
check("i086 extract oof", goals.extract_cv("OOF balanced accuracy: 0.5800") == 0.58)
check("i086 held-out line is not CV", goals.extract_cv("held-out balanced accuracy 0.6130") is None)
check("i086 last CV wins", goals.extract_cv("CV score 0.50\n5-fold CV balanced accuracy 0.61") == 0.61)
with tempfile.TemporaryDirectory() as td:
    old = goals.GOALS
    goals.GOALS = Path(td)
    gid = "g1"
    (Path(td) / gid).mkdir()
    base = {"id": gid, "round": 43, "jobs": {"enc2500": {"status": "finished", "round": 41,
            "method": "encoder 2500", "model_snap": ""}},
            "cv_log": [], "cv_seen": [], "best": None, "ladder": {"bar": None, "wins": []}}
    goals.save(dict(base))
    goals.note_best(gid, "enc2500", base["jobs"]["enc2500"], "5-fold CV balanced accuracy 0.6010\n[job finished, exit code 0]")
    g = goals.load(gid)
    check("i086 CV recorded with no model file", len(g["cv_log"]) == 1 and g["cv_log"][0]["cv"] == 0.6010)
    check("i086 best counts it, no fake file", g["best"]["cv"] == 0.6010 and g["best"]["file"] == ""
          and g["best"]["no_model_file"])
    check("i086 job cv + last_cv_round set", g["jobs"]["enc2500"]["cv"] == 0.6010 and g["last_cv_round"] == 43)
    goals.note_best(gid, "enc2500", base["jobs"]["enc2500"], "5-fold CV balanced accuracy 0.6010")
    check("i086 no double record", len(goals.load(gid)["cv_log"]) == 1)
    # a worse CV also records (information), best unchanged
    g = goals.load(gid); g["jobs"]["blend"] = {"status": "finished", "round": 43, "method": "blend"}
    goals.save(g)
    goals.note_best(gid, "blend", g["jobs"]["blend"], "CV balanced accuracy 0.5900")
    g = goals.load(gid)
    check("i086 worse CV recorded too", len(g["cv_log"]) == 2 and g["best"]["cv"] == 0.6010)
    # with a snapshot the best file is still kept
    snap = Path(td) / "model.py"; snap.write_text("# model\n")
    g["jobs"]["snapjob"] = {"status": "finished", "round": 43, "method": "snap", "model_snap": str(snap)}
    goals.save(g)
    goals.note_best(gid, "snapjob", g["jobs"]["snapjob"], "5-fold CV balanced accuracy 0.6200")
    g = goals.load(gid)
    check("i086 snapshot best file kept", g["best"]["cv"] == 0.62 and Path(g["best"]["file"]).is_file())
    check("i086 brief source has no fake file",
          "no model file was kept" in goals.next_operator(
              {"cv_log": [{"cv": 0.6, "method": "a"}, {"cv": 0.59, "method": "b"}, {"cv": 0.58, "method": "c"}],
               "best": {"cv": 0.6, "job": "j1", "file": ""}, "jobs": {}})[1])
    goals.GOALS = old

# ---------- i088 GPU crash diagnosis before retry
j = goals.classify_job({"status": "running", "pid": 0},
                       "RuntimeError: CUBLAS_STATUS_INTERNAL_ERROR when calling cublas\n[job finished, exit code 1]")
check("i088 CUBLAS internal is gpu, not oom/traceback", j["status"] == "crashed" and j["crash_kind"] == "gpu")
j = goals.classify_job({"status": "running", "pid": 0},
                       "torch.cuda.OutOfMemoryError: CUDA out of memory\n[job finished, exit code 1]")
check("i088 OOM still oom", j["crash_kind"] == "oom")
def fake_runner(args):
    if "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu" in args:
        return 0, "RTX 5090, 24455, 23000, 1455, 97, 71\n"
    return 0, "1234, 20000, python.exe\n5678, 3000, ollama.exe\n"
snap = goals.gpu_snapshot(runner=fake_runner)
check("i088 snapshot parses free VRAM + processes",
      snap["free_mb"] == 1455 and len(snap["processes"]) == 2 and snap["gpu"] == "RTX 5090")
snap = goals.gpu_snapshot(runner=lambda a: (_ for _ in ()).throw(FileNotFoundError("no nvidia-smi")))
check("i088 snapshot never raises", "error" in snap)
st = goals.parse_job_settings("python train.py --batch-size 32 --lr 1e-4 --seq-len 512 --bf16 --folds 5")
check("i088 settings parsed", st.get("batch_size") == "32" and st.get("precision") == "bf16"
      and st.get("seq_len") == "512" and st.get("folds") == "5")
job = {"status": "crashed", "crash_kind": "gpu", "exit": "1", "pid": 1234,
       "command": "python enc.py --batch 16 --bf16",
       "gpu_at_start": {"free_mb": 20000, "total_mb": 24455, "processes": []}}
d = goals.diagnose_gpu_crash(job, "CUBLAS_STATUS_INTERNAL_ERROR\n", snapshot=goals.gpu_snapshot(runner=fake_runner))
check("i088 diagnosis has error/settings/start+crash VRAM",
      "CUBLAS" in d["error"] and d["settings"]["batch_size"] == "16"
      and d["gpu_at_start"]["free_mb"] == 20000 and d["gpu_at_crash"]["free_mb"] == 1455)
check("i088 diagnosis names other GPU process + smoke",
      any("ollama" in c for c in d["likely_causes"]) and d["smoke_before_retry"])
check("i088 diagnosis text honest", "cause not proven" in goals.diagnosis_text(d)
      and "smoke test before" in goals.diagnosis_text(d))
check("i088 gpu crash not auto-retried as OOM", not goals.oom_retry_ok("crashed", "gpu", 0, "ckpt.pt"))
with tempfile.TemporaryDirectory() as td:
    old = goals.GOALS; goals.GOALS = Path(td); gid = "g2"; (Path(td) / gid).mkdir()
    goals.save({"id": gid, "round": 41, "jobs": {"enc2500_cv_r41": dict(job, status="crashed")}})
    d1 = goals.record_crash_diagnosis(gid, "enc2500_cv_r41", job, "CUBLAS_STATUS_INTERNAL_ERROR\n")
    d2 = goals.record_crash_diagnosis(gid, "enc2500_cv_r41", job, "CUBLAS_STATUS_INTERNAL_ERROR\n")
    g = goals.load(gid)
    check("i088 diagnosis saved on job once", g["jobs"]["enc2500_cv_r41"]["diagnosis"]["kind"] == "gpu"
          and d1 == d2 and "diagnosis" in (Path(td) / gid / "journal.md").read_text())
    goals.GOALS = old

# ---------- i089 past rounds count toward stuck
g = {"round": 43, "history": [{"round": r} for r in range(1, 44)],
     "score_log": [{"round": 1, "score": 0.6130}, {"round": 20, "score": 0.6130}, {"round": 42, "score": 0.6100}],
     "cv_log": [], "rounds_no_better_score": 2}  # adopted late: counter only 2
check("i089 stall from history", goals.stall_from_history(g) == 42)
check("i089 migration folds past in", goals.update_score_stall(g) == 42 and g["stall_history_counted"])
check("i089 next round increments, no recount", goals.update_score_stall(g) == 43)
g["cv_log"].append({"round": 44, "cv": 0.6200}); g["round"] = 44
check("i089 better CV resets", goals.update_score_stall(g) == 0)
g = {"round": 43, "history": [{"round": 43}], "score_log": [], "cv_log": [{"round": 40, "cv": 0.60}]}
check("i089 recent best, small stall", goals.stall_from_history(g) == 3)
g = {"round": 43, "history": [{"round": 43}], "score_log": [], "cv_log": []}
check("i089 no scores -> no history verdict", goals.stall_from_history(g) is None)
# resume: history must not re-stop
g = {"round": 44, "history": [{"round": 43}], "score_log": [{"round": 1, "score": 0.613}],
     "cv_log": [], "rounds_no_better_score": 0, "stall_history_counted": True,
     "stall_baseline_round": 44, "best_score_seen": 0.613}
check("i089 resumed goal gets fresh window", goals.update_score_stall(g) == 1)

# ---------- i090 one-page stuck summary + choices
g = {"id": "g3", "round": 43, "status": "needs_you", "goal": "held-out above 0.90",
     "checks": [{"text": "held-out balanced accuracy above 0.90"}],
     "rounds_no_better_score": 42, "stall_limit": 10,
     "cv_log": [{"round": 41, "cv": 0.6010, "job": "enc2500", "method": "encoder"}],
     "best": {"cv": 0.6010, "job": "enc2500", "round": 41, "file": ""},
     "score_log": [{"round": 1, "score": 0.6130}, {"round": 42, "score": 0.6100}],
     "tried": [{"r": 42, "what": "pool contrastive", "result": "CV 0.59", "verdict": "loss"}],
     "jobs": {"enc2500_cv_r41": {"status": "crashed", "crash_kind": "gpu", "exit": "1", "round": 41,
                                 "started": "2026-12-21T20:00:00", "ended": "2026-12-21T23:30:00",
                                 "diagnosis": {"error": "CUBLAS_STATUS_INTERNAL_ERROR"}},
              "train8b": {"status": "finished", "round": 40,
                          "started": "2026-12-21T19:00:00", "ended": "2026-12-22T01:00:00"}}}
s = goals.stuck_summary(g)
check("i090 summary scores", s["best_cv"]["cv"] == 0.6010 and s["best_heldout"] == 0.6130
      and s["last_heldout"] == 0.61 and s["target"] == 0.90 and s["cv_count"] == 1)
check("i090 summary tried/crashed/gpu hours", s["tried"][0]["what"] == "pool contrastive"
      and s["crashed_count"] == 1 and s["crashed_jobs"][0]["kind"] == "gpu" and s["gpu_hours"] == 9.5)
check("i090 three clear choices", [c["id"] for c in s["choices"]]
      == ["new_approach", "more_data", "different_target"])
txt = goals.stuck_summary_text(g)
check("i090 one-page text", "Best CV: 0.6010" in txt and "Best held-out: 0.6130" in txt
      and "GPU hours" in txt and "Try a new approach" in txt and "Change the target" in txt)

print(f"\ni086-i090: {N[0]}/{N[0]} PASS")
