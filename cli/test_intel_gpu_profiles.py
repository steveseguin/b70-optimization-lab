"""CPU-only tests for Intel PCI matching and Arcane sizing policy."""
import math
import unittest

if __package__:
    from .b70_cli import catalog, gpu_profiles as gpu
else:
    from b70_cli import catalog, gpu_profiles as gpu


class IdentificationTests(unittest.TestCase):
    def test_pci_skus_and_capacities(self):
        expected = {
            "b70": (("e223",), "BMG-G31", 32, 32),
            "b60": (("e211",), "BMG-G21", 20, 24),
            "b50": (("e212",), "BMG-G21", 16, 16),
            "b580": (("e209", "e20b"), "BMG-G21", 20, 12),
            "b570": (("e20c",), "BMG-G21", 18, 10),
            "a770": (("56a0",), "ACM-G10", 32, 16),
            "lnl": (("6420", "64a0", "64b0"), "LNL-M", None, None),
            "arl_h": (("7d51", "7dd1"), "ARL-H", None, None),
            "arl": (("7d41", "7d67", "b640"), "ARL", None, None),
            "max1100": (("0bd9", "0bda", "0bdb"), "PVC", 56, 48),
            "max1550": (("0bd5", "0bd6"), "PVC", 128, 128),
        }
        self.assertEqual(set(gpu.GPU_PROFILES), set(expected))
        for key, (ids, chip, cores, capacity) in expected.items():
            profile = gpu.GPU_PROFILES[key]
            self.assertEqual((profile.chip, profile.xe_cores, profile.vram_gib), (chip, cores, capacity))
            self.assertEqual(profile.shared_memory, capacity is None)
            self.assertEqual(profile.pci_ids, tuple(int(i, 16) for i in ids))
            for code in ids:
                for hint in (code, f" 0X{code.upper()}\n", int(code, 16), f"8086:{code}", f"0x8086:0x{code}"):
                    with self.subTest(key=key, hint=hint):
                        self.assertIs(gpu.match_gpu(hint), profile)

    def test_driver_and_marketing_names(self):
        names = {
            "b70": ("Intel(R) Arc(TM) Pro B70 Graphics", "B70", "Arc Pro B70 32 GiB (BMG-G31)"),
            "b60": ("intel® ARC™ pro b60", "Intel Arc Pro B60 Graphics"),
            "b50": ("Arc-Pro-B50",),
            "b580": ("Intel(R) Arc(TM) B580 Graphics",),
            "b570": ("Intel Arc B570 [Battlemage]",),
            "a770": ("Intel ARC A770 Limited Edition (16GB)",),
            "lnl": ("Core Ultra 200V", "Intel Core Ultra 7 258V", "Lunar Lake", "Arc 140V", "Arc 130V"),
            "arl_h": ("Arrow Lake-H", "ARL_H", "Intel Arc 140T GPU", "Arc 130T", "Core Ultra 9 285H"),
            "arl": ("Core Ultra Arrow Lake", "Arrow Lake-U", "Arrow Lake-S", "Arrow Lake-HX"),
            "max1100": ("Intel(R) Data Center GPU Max 1100", "PVC-1100"),
            "max1550": ("Intel Data Center GPU Max 1550", "Max1550"),
        }
        for key, aliases in names.items():
            profile = gpu.GPU_PROFILES[key]
            for name in (*aliases, profile.name):
                with self.subTest(name=name):
                    self.assertIs(gpu.match_gpu(name=name), profile)

    def test_precedence_and_vendor_checks(self):
        self.assertEqual(gpu.match_gpu("0xE211", "B70").key, "b60")
        self.assertEqual(gpu.match_gpu("ffff", "Arc B570", vendor="8086").key, "b570")
        self.assertIs(gpu.match_gpu("10de:e223", "B70"), gpu.UNKNOWN)
        self.assertIs(gpu.match_gpu("8086:e223", "B70", vendor=0x1002), gpu.UNKNOWN)
        self.assertIs(gpu.match_gpu("e223", vendor="invalid"), gpu.UNKNOWN)

    def test_ambiguous_or_unrelated_names(self):
        for name in ("", "Intel Arc Graphics", "Intel GPU", "BMG-G21", "BMG-G31", "Core Ultra",
                     "Arc Pro B65", "A770M", "B700", "XB60", "PVC", "Max 1100C", "Max 1550VG", "Max 1350"):
            with self.subTest(name=name):
                self.assertIs(gpu.match_gpu(name=name), gpu.UNKNOWN)

    def test_unknown_and_malformed_ids_do_not_invent_memory(self):
        for hint in (None, "", -1, 0x1E223, "0000:03:00.0", "0xe223junk", "e222", "5690", "0bd8", "7d55"):
            with self.subTest(hint=hint):
                p = gpu.match_gpu(hint)
                self.assertIs(p, gpu.UNKNOWN)
                self.assertIsNone(p.dpas)
                self.assertEqual(p.slm_bytes, 0)
                self.assertEqual(p.build_target, "spir64")
                self.assertEqual(p.safe_vram_gib(vram_gib=32, available_ram_gib=128), 0)

    def test_work_group_limits_and_architecture(self):
        families = {
            "Xe2-HPG": ("b70", "b60", "b50", "b580", "b570"),
            "Xe-HPG": ("a770",), "Xe2-LPG": ("lnl",), "Xe-LPG+": ("arl_h",),
            "Xe-HPC": ("max1100", "max1550"),
        }
        for arch, keys in families.items():
            for key in keys:
                with self.subTest(key=key):
                    p = gpu.GPU_PROFILES[key]
                    self.assertEqual(p.xe_arch, arch)
                    self.assertIs(p.dpas, True)
                    small = key in ("a770", "arl_h")
                    self.assertEqual(p.slm_bytes, (64 if small else 128) * 1024)
                    self.assertEqual(p.subgroup_sizes, (8, 16, 32) if small else (16, 32))
        self.assertIsNone(gpu.match_gpu(name="Arrow Lake").dpas)

    def test_build_choices_and_peer_expectations(self):
        for key, p in gpu.GPU_PROFILES.items():
            with self.subTest(key=key):
                target = {"BMG-G31": "intel_gpu_bmg_g31", "BMG-G21": "intel_gpu_bmg_g21",
                          "LNL-M": "intel_gpu_lnl_m"}.get(p.chip, "spir64")
                self.assertEqual(p.build_target, target)
                if p.shared_memory:
                    self.assertEqual(p.p2p, "none")
                elif p.chip == "PVC":
                    self.assertEqual(p.p2p, "xe-link-probe")
                elif key in ("b70", "b60", "b50"):
                    self.assertEqual(p.p2p, "probe")
                else:
                    self.assertEqual(p.p2p, "host-staged")


class BudgetTests(unittest.TestCase):
    def test_nominal_discrete_tiers(self):
        for key, budget in (("b570", 8.75), ("b580", 10.5), ("b50", 14), ("b60", 21),
                            ("b70", 28), ("max1100", 42), ("max1550", 112)):
            with self.subTest(key=key):
                p = gpu.GPU_PROFILES[key]
                self.assertEqual(p.safe_vram_gib(), budget)
                self.assertLess(budget, p.vram_gib)
                self.assertEqual(p.safe_vram_gib(vram_gib=256, free_gib=256), budget)

    def test_a770_needs_a_size_to_use_the_16_gib_tier(self):
        p = gpu.match_gpu("56a0")
        self.assertEqual(p.assumed_vram_gib, 8)
        self.assertEqual(p.safe_vram_gib(), 7)
        self.assertEqual(p.safe_vram_gib(vram_gib=8), 7)
        self.assertEqual(p.safe_vram_gib(vram_gib=16), 14)

    def test_free_memory_and_visible_tile_limit(self):
        p = gpu.match_gpu("e223")
        self.assertEqual(p.safe_vram_gib(free_gib=24), 20)
        self.assertEqual(p.safe_vram_gib(free_gib=3.99), 0)
        self.assertEqual(p.safe_vram_gib(vram_gib=16, free_gib=12), 10)
        self.assertEqual(gpu.match_gpu("0bd5").safe_vram_gib(vram_gib=64), 56)

    def test_shared_memory_never_uses_all_host_ram(self):
        for key in ("lnl", "arl_h", "arl"):
            with self.subTest(key=key):
                p = gpu.GPU_PROFILES[key]
                self.assertEqual(p.safe_vram_gib(vram_gib=32), 0)
                self.assertEqual(p.safe_vram_gib(available_ram_gib=4), 0)
                self.assertEqual(p.safe_vram_gib(available_ram_gib=6), 1)
                self.assertEqual(p.safe_vram_gib(available_ram_gib=16), 7)
                self.assertEqual(p.safe_vram_gib(available_ram_gib=32, vram_gib=6), 5)
                self.assertEqual(p.safe_vram_gib(available_ram_gib=32, free_gib=10), 8)

    def test_exhausted_or_invalid_readings(self):
        for bad in (0, -1, math.inf, math.nan):
            with self.subTest(value=bad):
                self.assertEqual(gpu.match_gpu("e223").safe_vram_gib(vram_gib=bad), 0)
                self.assertEqual(gpu.match_gpu("e223").safe_vram_gib(free_gib=bad), 0)
                self.assertEqual(gpu.match_gpu("64a0").safe_vram_gib(available_ram_gib=bad), 0)
                self.assertEqual(gpu.recommend_models([28, bad]), ())


class RecommendationTests(unittest.TestCase):
    def test_top_choices_by_tier(self):
        for budget, model, quant in (
            (2, "lfm2-vl-1.6b", "Q8_0"), (8.75, "qwen3.5-4b", "Q4_K_M"),
            (10.5, "qwen3.5-9b", "Q8_0"), (14, "gemma-4-12b", "Q8_0"),
            (21, "qwen3.8-27b-q4km", "Q4_K_M"), (28, "gemma-4-26b-a4b", "UD-Q8_K_XL"),
            (42, "qwen4-35b-a3b", "UD-Q4_K_XL"), (112, "qwen4-35b-a3b", "UD-Q4_K_XL"),
        ):
            with self.subTest(budget=budget):
                first = gpu.recommend_models([budget])[0]
                self.assertEqual((first.model_id, first.quant), (model, quant))

    def test_recommendations_track_the_real_catalog_and_cli_topologies(self):
        entries = {entry.id: entry for entry in catalog.built_in_catalog()}
        seen = set()
        for model in gpu.MODEL_PROFILES:
            with self.subTest(model=model.model_id):
                self.assertNotIn(model.model_id, seen)
                seen.add(model.model_id)
                entry = entries[model.model_id]
                main = next(f for f in entry.files if f.role == "main")
                self.assertIn(model.quant, main.filename)
                # gemma4_graph.hpp rejects TP for Gemma-4 E4B (single-card only).
                tp = (model.model_id != "gemma-4-e4b"
                      and (entry.engine == "inkling2" or entry.architecture in catalog.B70_UNIVERSAL_TP_ARCHS))
                self.assertEqual(model.tp2_gib is not None, tp)
                self.assertEqual(model.tp4_gib is not None, tp)
                weights = sum(f.bytes_size for f in entry.files if f.role in ("main", "shard"))
                for n, floor in ((1, model.single_gib), (2, model.tp2_gib), (4, model.tp4_gib)):
                    if floor is not None:
                        self.assertLess(weights / (n * 1024**3), floor)
                        self.assertIn(model, gpu.recommend_models([floor] * n))
                        self.assertNotIn(model, gpu.recommend_models([floor] * (n - 1) + [floor - 0.01]))

    def test_mixed_cards_are_limited_by_the_smallest_rank(self):
        self.assertEqual(gpu.recommend_models([28, 8.75]), gpu.recommend_models([8.75, 8.75]))
        self.assertEqual(gpu.recommend_models([28, 28])[0].model_id, "qwen4-35b-a3b")
        self.assertEqual(gpu.recommend_models([8.75] * 4)[0].model_id, "ornith-1.5-35b-a3b-q4-k-m")
        self.assertIn("UD-IQ4_XS", {m.quant for m in gpu.recommend_models([10.5, 10.5])})

    def test_no_suggestion_for_unsupported_tp_or_insufficient_memory(self):
        for ranks in (0, 3, 5, 6):
            self.assertEqual(gpu.recommend_models([28] * ranks), ())
        self.assertEqual(gpu.recommend_models([1.99]), ())
        self.assertEqual(gpu.recommend_models([0, 28]), ())


if __name__ == "__main__":
    unittest.main()
