"""patch_sglang_nvtx.py SCHEDULER_PY : one NVTX range per forward batch ("b2d <MODE> bs=<n>") around Scheduler.run_batch of the
SGLang 0.5.8 overlay (srt/managers/scheduler.py), active only when B2D_NVTX=1. Used for the 12-20 profile (docs/RESULTS_1220.md).
The front (simlingo_sgl_front_v2.py) and the engine (sgl_engine.py) carry their own NVTX ranges under the same switch."""
import sys
path = sys.argv[1]; s = open(path).read()
a = ("    def run_batch(\n        self,\n        batch: ScheduleBatch,\n        pp_proxy_tensors: Optional[PPProxyTensors] = None,\n"
     "    ) -> Union[GenerationBatchResult, EmbeddingBatchResult]:\n        \"\"\"Run a batch.\"\"\"\n")
b = ("    def run_batch(self, batch, pp_proxy_tensors=None):  # b2d 12-20: one NVTX range per forward batch when B2D_NVTX=1\n"
     "        if os.environ.get(\"B2D_NVTX\") != \"1\":\n"
     "            return self._run_batch_b2d(batch, pp_proxy_tensors)\n"
     "        torch.cuda.nvtx.range_push(\"b2d %s bs=%d\" % (getattr(batch.forward_mode, \"name\", batch.forward_mode), len(batch.reqs)))\n"
     "        try:\n"
     "            return self._run_batch_b2d(batch, pp_proxy_tensors)\n"
     "        finally:\n"
     "            torch.cuda.nvtx.range_pop()\n\n"
     "    def _run_batch_b2d(\n        self,\n        batch: ScheduleBatch,\n        pp_proxy_tensors: Optional[PPProxyTensors] = None,\n"
     "    ) -> Union[GenerationBatchResult, EmbeddingBatchResult]:\n        \"\"\"Run a batch.\"\"\"\n")
if "_run_batch_b2d" in s: print("already patched"); sys.exit(0)
assert s.count(a) == 1, "run_batch signature not found"
open(path, "w").write(s.replace(a, b)); print("ok", path)
