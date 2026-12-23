# Owner(s): ["module: inductor"]

import base64
import errno
import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch._inductor.codecache import PyCodeCache
from torch._inductor.codegen import triton
from torch._inductor.runtime import benchmark_file_cache as bundle
from torch._inductor.runtime.autotune_cache import AutotuneCache, AutotuneCacheArtifact
from torch._inductor.runtime.cache_dir_utils import temporary_cache_dir
from torch._inductor.runtime.triton_compat import Config, HAS_TRITON
from torch._inductor.virtualized import V
from torch.compiler._cache import CacheArtifactManager
from torch.testing._internal.common_utils import (
    HardwareClassification,
    IS_WINDOWS,
    run_tests,
    TestCase,
)
from torch.utils._appending_byte_serializer import (
    AppendingByteSerializer,
    BytesReader,
    BytesWriter,
)
from torch.utils._ordered_set import OrderedSet


PERF = "ab/c" + "b" * 51 + ".kernel_perf"
WINNER = "ab/" + "a" * 64 + ".best_config"
WINNER_DATA = b'{"configs_hash":"candidates","num_stages":1,"num_warps":4}'
SOURCE = b"source and input contract"
COMPATIBILITY = {"compiler": "test", "device": "test"}


class BenchmarkFileCacheTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory).resolve()

    def seed(self):
        source = self.root / "source"
        bundle.atomic_write(source / PERF, b"0.01 0.002")
        bundle.atomic_write((source / PERF).with_suffix(".py"), SOURCE)
        bundle.atomic_write(source / WINNER, WINNER_DATA)
        data, rejected = bundle.make_bundle(source, COMPATIBILITY)
        self.assertEqual(rejected, {})
        return data

    def restore(self, data):
        destination = self.root / "restored"
        entries = bundle.validate_bundle(data, COMPATIBILITY)
        self.assertEqual(
            bundle.restore_bundle(data, destination, COMPATIBILITY), len(entries)
        )
        bundle.begin_recording(destination, entries)
        return destination

    def test_compatibility_survives_json_round_trip(self):
        compatibility = {"device": {"capability": (9, 0)}}
        data, rejected = bundle.make_bundle(self.root, compatibility)
        self.assertEqual(rejected, {})
        self.assertEqual(bundle.validate_bundle(data, compatibility), {})
        with self.assertRaisesRegex(ValueError, "incompatible"):
            bundle.validate_bundle(data, {"device": {"capability": (8, 0)}})

    def test_restore_validates_contract_paths_and_digests(self):
        data = self.seed()
        destination = self.root / "target"
        for field in COMPATIBILITY:
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "incompatible"),
            ):
                bundle.restore_bundle(
                    data, destination, {**COMPATIBILITY, field: "other"}
                )
        for path in ("../escape.best_config", "/absolute.best_config", "ab/module.py"):
            modified = json.loads(data)
            modified["entries"][path] = modified["entries"].pop(WINNER)
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "unsafe"):
                bundle.restore_bundle(
                    bundle.encode(modified), destination, COMPATIBILITY
                )
        modified = json.loads(data)
        modified["entries"][WINNER] = "0" * 64
        with self.assertRaisesRegex(ValueError, "digest"):
            bundle.restore_bundle(bundle.encode(modified), destination, COMPATIBILITY)
        del modified["entries"][WINNER]
        with self.assertRaisesRegex(ValueError, "unexpected"):
            bundle.restore_bundle(bundle.encode(modified), destination, COMPATIBILITY)
        self.assertFalse(destination.exists())

    def test_snapshot_uses_megacache_and_isolates_other_compilations(self):
        other_key = "ab/" + "f" * 64 + ".best_config"
        with CacheArtifactManager.with_fresh_cache():
            CacheArtifactManager.record_artifact(
                AutotuneCacheArtifact.type(), other_key, json.loads(WINNER_DATA)
            )
            stream = base64.b64decode(json.loads(self.seed())["artifacts"])
            self.assertTrue(CacheArtifactManager.need_serialize())
            saved = torch.compiler.save_cache_artifacts()
            if saved is None:
                raise AssertionError("expected the existing autotune artifacts")
            _, other_info = saved
            self.assertEqual(other_info.autotune_artifacts, [other_key])

        destination = self.root / "native"
        with temporary_cache_dir(str(destination)):
            info = torch.compiler.load_cache_artifacts(stream)
            if info is None:
                raise AssertionError("expected valid MegaCache artifacts")
            self.assertEqual(info.autotune_artifacts, [WINNER])
            self.assertEqual(info.artifacts["kernel_perf"], [PERF])
            self.assertEqual((destination / WINNER).read_bytes(), WINNER_DATA)
            path = destination / PERF
            bundle.atomic_write(path.with_suffix(".py"), SOURCE)
            self.assertEqual(bundle.load_performance(str(path), 2), (0.01, 0.002))
            bundle.atomic_write(path.with_suffix(".py"), b"changed")
            self.assertIsNone(bundle.load_performance(str(path), 2))
            self.assertEqual(bundle.read_events(destination), [])

    def test_source_bound_timing_round_trip(self):
        source = self.root / "producer" / PERF
        bundle.atomic_write(source.with_suffix(".py"), SOURCE)
        artifact = bundle.timing_artifact(source, PERF, b"0.25")
        stream = CacheArtifactManager.serialize_artifacts([artifact])
        destination = self.root / "native"
        path = destination / PERF
        with temporary_cache_dir(str(destination)):
            torch.compiler.load_cache_artifacts(stream)
            bundle.atomic_write(path.with_suffix(".py"), SOURCE)
            self.assertEqual(bundle.load_performance(str(path), 1), (0.25,))
            bundle.atomic_write(path.with_suffix(".py"), b"other")
            self.assertIsNone(bundle.load_performance(str(path), 1))

    def timing_content(self, timing):
        path = self.root / "producer" / PERF
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        return bundle.timing_artifact(path, PERF, timing).content

    def test_native_timing_requires_matching_environment(self):
        path = self.root / PERF
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        artifact = bundle.timing_artifact(path, PERF, b"1")
        with (
            temporary_cache_dir(str(self.root)),
            patch("torch._inductor.codecache.torch_key", return_value=b"other"),
        ):
            self.assertEqual(artifact.populate_cache_group([artifact]), [])
            self.assertFalse(path.exists())
        with temporary_cache_dir(str(self.root)):
            self.assertEqual(artifact.populate_cache_group([artifact]), [artifact])
            self.assertEqual(bundle.load_performance(str(path), 1), (1.0,))

    def test_interrupted_import_keeps_source_validation(self):
        path = self.root / PERF
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        artifact = bundle.timing_artifact(path, PERF, b"1")
        write = bundle.atomic_write

        def interrupt_after_payload(target, data):
            write(target, data)
            if target == path:
                raise SystemExit

        with (
            temporary_cache_dir(str(self.root)),
            patch.object(bundle, "atomic_write", side_effect=interrupt_after_payload),
            self.assertRaises(SystemExit),
        ):
            artifact.populate_cache()
        self.assertEqual(bundle.load_performance(str(path), 1), (1.0,))
        bundle.atomic_write(path.with_suffix(".py"), b"changed")
        self.assertIsNone(bundle.load_performance(str(path), 1))

    def test_native_timing_accepts_symlink_cache_root(self):
        link = self.root / "link"
        try:
            link.symlink_to(self.root, target_is_directory=True)
        except OSError as error:
            self.skipTest(str(error))
        path = self.root / PERF
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        artifact = bundle.timing_artifact(path, PERF, b"1")
        with patch.object(bundle, "cache_dir", return_value=str(link)):
            artifact.populate_cache()
        self.assertEqual(bundle.load_performance(str(path), 1), (1.0,))

    def test_native_megacache_skips_invalid_timing_and_loads_later_groups(self):
        destination = self.root / "native"
        valid = "ab/" + "d" * 52 + ".kernel_perf"
        content = self.timing_content(b"1")
        stream = CacheArtifactManager.serialize_artifacts(
            [
                bundle.KernelPerformanceCacheArtifact(PERF, b"{}"),
                bundle.KernelPerformanceCacheArtifact(valid, content),
                AutotuneCacheArtifact(WINNER, WINNER_DATA),
            ]
        )
        with temporary_cache_dir(str(destination)):
            info = torch.compiler.load_cache_artifacts(stream)
            if info is None:
                raise AssertionError("expected valid MegaCache artifacts")
            self.assertEqual(info.artifacts["kernel_perf"], [valid])
            self.assertFalse((destination / PERF).exists())
            self.assertEqual((destination / valid).read_bytes(), b"1")
            self.assertEqual((destination / WINNER).read_bytes(), WINNER_DATA)

    def test_native_megacache_skips_unavailable_timing_store(self):
        destination = self.root / "native"
        content = self.timing_content(b"1")
        stream = CacheArtifactManager.serialize_artifacts(
            [
                bundle.KernelPerformanceCacheArtifact(PERF, content),
                AutotuneCacheArtifact(WINNER, WINNER_DATA),
            ]
        )
        with (
            temporary_cache_dir(str(destination)),
            patch.object(bundle, "_install", side_effect=ValueError("symlink root")),
        ):
            info = torch.compiler.load_cache_artifacts(stream)
            if info is None:
                raise AssertionError("expected valid MegaCache artifacts")
            self.assertNotIn("kernel_perf", info.artifacts)
            self.assertEqual((destination / WINNER).read_bytes(), WINNER_DATA)

    def test_native_megacache_preserves_existing_timings_and_continues(self):
        destination = self.root / "native"
        local = destination / PERF
        other = "ab/" + "d" * 52 + ".kernel_perf"
        third = "ab/" + "e" * 52 + ".kernel_perf"
        content = self.timing_content(b"0.01 0.002")
        stream = CacheArtifactManager.serialize_artifacts(
            [
                bundle.KernelPerformanceCacheArtifact(PERF, content),
                bundle.KernelPerformanceCacheArtifact(other, content),
                bundle.KernelPerformanceCacheArtifact(third, content),
                AutotuneCacheArtifact(WINNER, WINNER_DATA),
            ]
        )
        bundle.atomic_write(local, b"1 2")
        with (
            temporary_cache_dir(str(destination)),
            patch.object(bundle, "atomic_write", wraps=bundle.atomic_write) as write,
        ):
            for _ in range(2):
                self.assertIsNotNone(torch.compiler.load_cache_artifacts(stream))
                self.assertEqual(bundle.load_performance(str(local), 2), (1.0, 2.0))
                self.assertEqual((destination / WINNER).read_bytes(), WINNER_DATA)
                (destination / WINNER).unlink()
        self.assertEqual((destination / third).read_bytes(), b"0.01 0.002")
        self.assertEqual(
            sum(call.args[0].name == bundle._MARKER for call in write.call_args_list), 1
        )
        imported = destination / other
        self.assertEqual(imported.read_bytes(), b"0.01 0.002")
        self.assertIsNone(bundle.load_performance(str(imported), 2))
        bundle.atomic_write(imported.with_suffix(".py"), SOURCE)
        self.assertEqual(bundle.load_performance(str(imported), 2), (0.01, 0.002))

    def test_reject_oversized_content_before_serialization(self):
        bundle.atomic_write(self.root / WINNER, WINNER_DATA)
        with (
            patch.object(bundle, "MAX_BUNDLE_BYTES", len(WINNER_DATA)),
            patch.object(CacheArtifactManager, "serialize_artifacts") as serialize,
            self.assertRaisesRegex(ValueError, "benchmark bundle size"),
        ):
            bundle.make_bundle(self.root, COMPATIBILITY)
        serialize.assert_not_called()

    def test_truncated_megacache_fields_fail_at_eof(self):
        writer = BytesWriter()
        writer.write_uint64(1)
        reader = BytesReader(writer.to_bytes())
        with self.assertRaisesRegex(ValueError, "Truncated"):
            reader.read_bytes()
        with self.assertRaisesRegex(ValueError, "Truncated"):
            reader.read_uint64()

    def test_version_mismatch_reports_the_stored_version(self):
        writer = BytesWriter()
        writer.write_uint64(999)
        with self.assertRaisesRegex(AssertionError, "version mismatch.*999"):
            AppendingByteSerializer.to_list(
                writer.to_bytes(), deserialize_fn=BytesReader.read_bytes
            )

    def test_legacy_snapshot_migrates_with_original_policy(self):
        entries = {
            path: {
                "payload": base64.b64encode(payload).decode(),
                "sha256": bundle.digest(payload),
            }
            for path, payload in ((PERF, b"0.01 0.002"), (WINNER, WINNER_DATA))
        }
        entries[PERF].update(
            module_sha256=bundle.digest(SOURCE), benchmark_policy="old"
        )
        legacy = {"schema": 1, "compatibility": COMPATIBILITY, "entries": entries}
        destination = self.restore(bundle.encode(legacy))
        data, rejected = bundle.make_bundle(
            destination, COMPATIBILITY, performance_policy="new"
        )
        self.assertEqual(rejected, {})
        self.assertIn("artifacts", json.loads(data))
        migrated = bundle.validate_bundle(data, COMPATIBILITY)
        self.assertEqual(migrated[PERF]["benchmark_policy"], "old")
        self.assertEqual(migrated[WINNER]["payload"], WINNER_DATA)
        native = self.root / "native"
        with temporary_cache_dir(str(native)):
            stream = base64.b64decode(json.loads(data)["artifacts"])
            torch.compiler.load_cache_artifacts(stream)
            self.assertFalse((native / PERF).exists())
            self.assertEqual((native / WINNER).read_bytes(), WINNER_DATA)
        entries[PERF]["module_sha256"] = "invalid"
        with self.assertRaisesRegex(ValueError, "source identity"):
            bundle.validate_bundle(bundle.encode(legacy), COMPATIBILITY)

    def test_scoped_restore_validates_all_megacache_artifacts_before_writing(self):
        snapshot = json.loads(self.seed())
        destination = self.root / "target"
        winner = AutotuneCacheArtifact(WINNER, WINNER_DATA)
        timing = bundle.KernelPerformanceCacheArtifact(
            PERF, bundle.encode({"timing": "0.01 0.002", "module_sha256": "invalid"})
        )
        for artifacts, reason in (
            ([winner, winner], "duplicate"),
            ([winner], "missing"),
            ([winner, timing], "source identity"),
            ([winner, AutotuneCacheArtifact(PERF, b"0.01 0.002")], "artifact type"),
        ):
            stream = CacheArtifactManager.serialize_artifacts(artifacts)
            snapshot["artifacts"] = base64.b64encode(stream).decode()
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, reason),
            ):
                bundle.restore_bundle(
                    bundle.encode(snapshot), destination, COMPATIBILITY
                )
            self.assertFalse(destination.exists())

    def test_short_write_preserves_following_event(self):
        bundle.begin_recording(self.root, {})
        write = os.write

        def short_write(fd, data):
            return write(fd, data[:16])

        with patch.object(os, "write", side_effect=short_write):
            bundle.record_winner(str(self.root / WINNER), False, "first")
        bundle.record_winner(str(self.root / WINNER), False, "second")
        self.assertEqual(
            [event["reason"] for event in bundle.read_events(self.root)],
            ["first", "second"],
        )

    def test_read_events_skips_broken_records_across_workers(self):
        first = {"timestamp_ns": 1, "outcome": "write"}
        middle = {"timestamp_ns": 2, "outcome": "performance_miss"}
        last = {"timestamp_ns": 3, "outcome": "write"}
        (self.root / ".benchmark_events_1.jsonl").write_bytes(
            bundle.encode(first) + b"\n" + bundle.encode(last) + b'\n{"timestamp_ns":'
        )
        (self.root / ".benchmark_events_2.jsonl").write_bytes(
            b'{}\n{"timestamp_ns":"bad"}\n\xff\n' + bundle.encode(middle) + b"\n"
        )
        self.assertEqual(bundle.read_events(self.root), [first, middle, last])

    def test_partial_miss_and_export_end_observation(self):
        destination = self.restore(self.seed())
        path = destination / PERF
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        missing = path.with_name("c" + "e" * 51 + ".kernel_perf")
        self.assertIsNone(bundle.load_performance(str(missing), 2))
        self.assertEqual(bundle.load_performance(str(path), 2), (0.01, 0.002))
        events = bundle.read_events(destination)
        self.assertEqual(
            [event["outcome"] for event in events],
            ["performance_miss", "performance_accepted"],
        )
        data, rejected = bundle.make_bundle(destination, COMPATIBILITY)
        self.assertEqual(rejected, {})
        self.assertEqual(data, self.seed())
        bundle.atomic_write(path.with_suffix(".py"), b"changed")
        self.assertIsNone(bundle.load_performance(str(path), 2))
        self.assertEqual(bundle.read_events(destination), events)

    def test_policy_bound_timing_requires_matching_consumer(self):
        self.seed()
        data, _ = bundle.make_bundle(
            self.root / "source", COMPATIBILITY, performance_policy="producer"
        )
        destination = self.root / "consumer"
        bundle.restore_bundle(data, destination, COMPATIBILITY)
        path = destination / PERF
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        self.assertIsNone(bundle.load_performance(str(path), 2))
        bundle.begin_recording(destination, {}, performance_policy="producer")
        self.assertEqual(bundle.load_performance(str(path), 2), (0.01, 0.002))
        bundle.atomic_write(path, b"0.05 0.01")
        self.assertIsNone(bundle.load_performance(str(path), 2))
        path.with_suffix(".py").unlink()
        _, rejected = bundle.make_bundle(destination, COMPATIBILITY)
        self.assertIn(PERF, rejected)

    def replace_timing_after_read(self, path):
        read = Path.read_bytes

        def replace(file):
            data = read(file)
            if file == path:
                bundle.atomic_write(path, b"0.05 0.01")
                bundle.record_write(str(path))
            return data

        return patch.object(Path, "read_bytes", replace)

    def test_worker_replacement_during_export_keeps_original_policy(self):
        destination = self.restore(self.seed())
        path = destination / PERF
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        with self.replace_timing_after_read(path):
            data, rejected = bundle.make_bundle(
                destination, COMPATIBILITY, performance_policy="different"
            )
        self.assertEqual(rejected, {})
        entry = bundle.validate_bundle(data, COMPATIBILITY)[PERF]
        self.assertEqual(entry["payload"], b"0.01 0.002")
        self.assertNotIn("benchmark_policy", entry)

    def test_worker_replacement_does_not_reclassify_incompatible_bytes(self):
        destination = self.restore(self.seed())
        path = destination / PERF
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        bundle.begin_recording(destination, {}, performance_policy="different")
        with self.replace_timing_after_read(path):
            self.assertIsNone(bundle.load_performance(str(path), 2))
        self.assertEqual(bundle.load_performance(str(path), 2), (0.05, 0.01))

    def test_worker_replacement_exports_current_timing_and_policy(self):
        destination = self.restore(self.seed())
        path = destination / PERF
        bundle.atomic_write(path, b"0.05 0.01")
        bundle.atomic_write(path.with_suffix(".py"), b"new source")
        data, rejected = bundle.make_bundle(
            destination, COMPATIBILITY, performance_policy="worker"
        )
        self.assertEqual(rejected, {})
        entry = bundle.validate_bundle(data, COMPATIBILITY)[PERF]
        self.assertEqual(entry["payload"], b"0.05 0.01")
        self.assertEqual(entry["module_sha256"], bundle.digest(b"new source"))
        self.assertEqual(entry["benchmark_policy"], "worker")

    @unittest.skipIf(IS_WINDOWS, "creating symlinks may require elevated privileges")
    def test_restore_refuses_symlink_destination(self):
        data = self.seed()
        destination = self.root / "target"
        destination.mkdir()
        link_target = self.root / "outside"
        link_target.mkdir()
        (destination / "ab").symlink_to(link_target, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "occupied"):
            bundle.restore_bundle(data, destination, COMPATIBILITY)
        self.assertEqual(list(link_target.iterdir()), [])

    def test_restore_rolls_back_and_can_retry(self):
        data = self.seed()
        destination = self.root / "target"
        write = bundle.atomic_write

        def fail_on_performance(path, payload):
            if path == destination / PERF:
                self.assertTrue((destination / WINNER).is_file())
                raise OSError(errno.ENOSPC, "out of space")
            write(path, payload)

        with patch.object(bundle, "atomic_write", side_effect=fail_on_performance):
            with self.assertRaisesRegex(OSError, "out of space"):
                bundle.restore_bundle(data, destination, COMPATIBILITY)
        self.assertFalse((destination / PERF).exists())
        self.assertFalse((destination / WINNER).exists())
        self.assertFalse((destination / ".benchmark_file_cache.json").exists())
        self.assertEqual(bundle.restore_bundle(data, destination, COMPATIBILITY), 2)

    def test_restore_refuses_occupied_destination(self):
        data = self.seed()
        destination = self.root / "target"
        bundle.atomic_write(destination / PERF, b"1 2")
        with self.assertRaisesRegex(ValueError, "occupied"):
            bundle.restore_bundle(data, destination, COMPATIBILITY)
        self.assertEqual((destination / PERF).read_bytes(), b"1 2")
        self.assertFalse((destination / WINNER).exists())
        perf_path = destination / PERF
        perf_path.unlink()
        perf_path.with_name(f".{perf_path.name}.written").touch()
        with self.assertRaisesRegex(ValueError, "occupied"):
            bundle.restore_bundle(data, destination, COMPATIBILITY)

    def test_validate_rejects_malformed_and_nonfinite_payloads(self):
        for data in (
            b"inf",
            b"nan",
            b"-0.5 0.1",
            b"0.1 -0.5",
            b"1 2 3",
        ):
            with (
                self.subTest(data=data),
                self.assertRaisesRegex(ValueError, "invalid performance measurement"),
            ):
                bundle.validate_payload(PERF, data)
        with self.assertRaisesRegex(ValueError, "entry size"):
            bundle.validate_payload(PERF, b"")
        with self.assertRaisesRegex(ValueError, "convert string to float"):
            bundle.validate_payload(PERF, b"failure")
        for data, reason in (
            (b"[]", "missing winner"),
            (b"{}", "missing winner"),
            (b"{", "property name"),
            (WINNER_DATA[:-1] + b',"time_taken_ms":NaN}', "nonfinite"),
        ):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, reason):
                bundle.validate_payload(WINNER, data)
        with self.assertRaisesRegex(ValueError, "failed winner measurement"):
            bundle.validate_payload(WINNER, WINNER_DATA[:-1] + b',"time_taken_ms":"1"}')
        with patch.object(bundle.json, "loads", side_effect=RecursionError):
            with self.assertRaisesRegex(ValueError, "nesting is too deep"):
                bundle.validate_bundle(b"{}", COMPATIBILITY)

    def test_observed_performance_reuse_requires_matching_source(self):
        destination = self.restore(self.seed())
        path = destination / PERF
        self.assertFalse(path.with_suffix(".py").exists())
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        self.assertEqual(bundle.load_performance(str(path), 2), (0.01, 0.002))
        event = bundle.read_events(destination)[-1]
        self.assertEqual(event["outcome"], "performance_accepted")
        self.assertTrue(event["imported"])
        self.assertIsNone(bundle.load_performance(str(path), 2, bypass=True))
        self.assertEqual(
            bundle.read_events(destination)[-1]["outcome"], "performance_bypass"
        )
        bundle.atomic_write(path.with_suffix(".py"), b"changed candidate catalog")
        self.assertIsNone(bundle.load_performance(str(path), 2))
        self.assertEqual(
            bundle.read_events(destination)[-1]["outcome"], "performance_rejected"
        )

    def test_recording_preserves_provenance_from_all_restores(self):
        first_policy = "first-policy"
        current_policy = "current-policy"
        second_perf = "ab/c" + "d" * 51 + ".kernel_perf"
        destination = self.root / "restored"
        for relative, policy in ((PERF, first_policy), (second_perf, current_policy)):
            source = self.root / policy / relative
            bundle.atomic_write(source, b"0.01 0.002")
            bundle.atomic_write(source.with_suffix(".py"), SOURCE)
            data, rejected = bundle.make_bundle(
                self.root / policy, COMPATIBILITY, performance_policy=policy
            )
            self.assertEqual(rejected, {})
            self.assertEqual(bundle.restore_bundle(data, destination, COMPATIBILITY), 1)
            bundle.atomic_write((destination / relative).with_suffix(".py"), SOURCE)

        entries = bundle.validate_bundle(data, COMPATIBILITY)
        bundle.begin_recording(destination, entries, performance_policy=current_policy)
        self.assertIsNone(bundle.load_performance(str(destination / PERF), 2))
        self.assertEqual(
            bundle.read_events(destination)[-1]["reason"],
            "performance benchmark policy mismatch",
        )
        self.assertEqual(
            bundle.load_performance(str(destination / second_perf), 2), (0.01, 0.002)
        )
        self.assertTrue(bundle.read_events(destination)[-1]["imported"])

        data, rejected = bundle.make_bundle(
            destination, COMPATIBILITY, performance_policy=current_policy
        )
        self.assertEqual(rejected, {})
        entries = bundle.validate_bundle(data, COMPATIBILITY)
        self.assertEqual(entries[PERF]["benchmark_policy"], first_policy)
        self.assertEqual(entries[second_perf]["benchmark_policy"], current_policy)

    def test_reexport_skips_timing_with_missing_manifest_digest(self):
        self.seed()
        source = self.root / "source"
        bundle.begin_recording(source, {PERF: {"module_sha256": bundle.digest(SOURCE)}})
        data, rejected = bundle.make_bundle(source, COMPATIBILITY)
        self.assertEqual(list(rejected), [PERF])
        entries = bundle.validate_bundle(data, COMPATIBILITY)
        self.assertNotIn(PERF, entries)
        self.assertEqual(entries[WINNER]["payload"], WINNER_DATA)

    def test_reexport_preserves_missing_imported_performance_policy(self):
        destination = self.restore(self.seed())
        policy = "current-policy"
        data, rejected = bundle.make_bundle(
            destination, COMPATIBILITY, performance_policy=policy
        )
        self.assertEqual(rejected, {})
        entries = bundle.validate_bundle(data, COMPATIBILITY)
        self.assertNotIn("benchmark_policy", entries[PERF])

        replay = self.root / "replay"
        bundle.restore_bundle(data, replay, COMPATIBILITY)
        bundle.begin_recording(replay, entries, performance_policy=policy)
        path = replay / PERF
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        self.assertIsNone(bundle.load_performance(str(path), 2))
        self.assertEqual(
            bundle.read_events(replay)[-1]["reason"],
            "performance benchmark policy mismatch",
        )

        bundle.atomic_write(path, b"0.01 0.002")
        bundle.record_write(str(path))
        data, rejected = bundle.make_bundle(
            replay, COMPATIBILITY, performance_policy=policy
        )
        self.assertEqual(rejected, {})
        entries = bundle.validate_bundle(data, COMPATIBILITY)
        self.assertEqual(entries[PERF]["benchmark_policy"], policy)

    def test_unrecorded_performance_uses_stock_parsing(self):
        path = self.root / PERF
        self.assertIsNone(bundle.load_performance(str(path), 1))
        bundle.atomic_write(path, b" 0.01 \n")
        self.assertEqual(bundle.load_performance(str(path), 1), (0.01,))
        bundle.atomic_write(path, b"0.01 0.002")
        self.assertEqual(bundle.load_performance(str(path), 2), (0.01, 0.002))
        with self.assertRaisesRegex(ValueError, "convert string to float"):
            bundle.load_performance(str(path), 1)
        self.assertIsNone(bundle.load_performance(str(path), 1, bypass=True))
        bundle.record_write(str(path))
        self.assertEqual(bundle.read_events(self.root), [])

    def test_recording_reuses_marker_and_reads_performance_once_per_lookup(self):
        destination = self.restore(self.seed())
        path = destination / PERF
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        with patch.object(
            Path, "read_bytes", autospec=True, side_effect=Path.read_bytes
        ) as read_bytes:
            for _ in range(2):
                self.assertEqual(bundle.load_performance(str(path), 2), (0.01, 0.002))
        reads = [args[0] for args, _ in read_bytes.call_args_list]
        self.assertEqual(reads.count(destination / ".benchmark_file_cache.json"), 1)
        self.assertEqual(reads.count(path), 2)
        self.assertTrue(bundle.read_events(destination)[-1]["imported"])

        bundle.begin_recording(destination, {}, performance_policy="different-policy")
        self.assertIsNone(bundle.load_performance(str(path), 2))
        bundle.begin_recording(destination, {})
        self.assertEqual(bundle.load_performance(str(path), 2), (0.01, 0.002))
        self.assertTrue(bundle.read_events(destination)[-1]["imported"])

    def test_negative_fused_timing_can_be_reused_locally_and_imported(self):
        path = self.root / PERF
        bundle.begin_recording(self.root, {})
        bundle.atomic_write(path, b"-0.5")
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        bundle.record_write(str(path))
        self.assertEqual(bundle.load_performance(str(path), 1), (-0.5,))
        self.assertFalse(bundle.read_events(self.root)[-1]["imported"])

        data, rejected = bundle.make_bundle(self.root, COMPATIBILITY)
        self.assertEqual(rejected, {})
        destination = self.restore(data)
        path = destination / PERF
        bundle.atomic_write(path.with_suffix(".py"), SOURCE)
        self.assertEqual(bundle.load_performance(str(path), 1), (-0.5,))
        self.assertTrue(bundle.read_events(destination)[-1]["imported"])

        bundle.atomic_write(path, b"inf")
        bundle.record_write(str(path))
        self.assertEqual(bundle.load_performance(str(path), 1), (float("inf"),))
        self.assertFalse(bundle.read_events(destination)[-1]["imported"])
        _, rejected = bundle.make_bundle(destination, COMPATIBILITY)
        self.assertIn(PERF, rejected)

    def autotune_cache(self, root):
        cache = AutotuneCache.create(
            {"autotune_local_cache": True, "autotune_remote_cache": False},
            str((root / PERF).with_suffix(".py")),
            "candidates",
        )
        if cache is None or cache.local_cache is None:
            raise AssertionError("expected a stock local autotune cache")
        return cache, Path(cache.local_cache[1])

    @unittest.skipUnless(HAS_TRITON, "requires the Triton Python package")
    def test_winner_uses_stock_admission_with_and_without_restore(self):
        candidate = Config({"XBLOCK": 128}, num_warps=4, num_stages=1, maxnreg=64)
        candidate.extra_options = {"waves_per_eu": 2}
        cache, path = self.autotune_cache(self.root)
        cache.save(candidate, 3_000_000)
        cache_key = cache._prepare_key(str((self.root / PERF).with_suffix(".py")))
        self.assertEqual(
            str(path), cache._make_local_cache_key(str(path.parent), cache_key)
        )
        self.assertEqual(cache.read_best({}, [candidate]), candidate)
        self.assertEqual(
            json.loads(path.read_bytes())["extra_options"], {"waves_per_eu": 2}
        )
        self.assertEqual(bundle.read_events(self.root), [])

        data, rejected = bundle.make_bundle(self.root, COMPATIBILITY)
        self.assertEqual(rejected, {})
        destination = self.restore(data)
        restored, restored_path = self.autotune_cache(destination)
        self.assertEqual(
            restored_path.relative_to(destination), path.relative_to(self.root)
        )
        self.assertEqual(restored.read_best({}, [candidate]), candidate)
        event = bundle.read_events(destination)[-1]
        self.assertEqual(event["outcome"], "winner_accepted")
        self.assertTrue(event["imported"])
        restored.configs_hash = "changed_candidates"
        self.assertIsNone(restored.read_best({}, [candidate]))
        self.assertEqual(
            bundle.read_events(destination)[-1]["outcome"], "winner_rejected"
        )


class FusionBenchmarkRejectionTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / PERF
        bundle.atomic_write(self.path.with_suffix(".py"), SOURCE)
        self.device = torch.device("cpu", 0)
        self.scheduler = triton.TritonScheduling(None)
        self.module = SimpleNamespace(
            __file__=str(self.path.with_suffix(".py")),
            get_args=Mock(return_value=()),
            call=Mock(),
            triton_=SimpleNamespace(
                clone_args=Mock(return_value=((), {})),
                launchers=[SimpleNamespace(n_spills=0)],
                mutated_arg_names=[],
            ),
        )
        graph = Mock(
            device_type="cpu",
            get_current_device_or_throw=lambda: self.device,
            removed_buffers=OrderedSet(),
            inplaced_to_remove=OrderedSet(),
        )
        self.enterContext(V.set_graph_handler(graph))
        self.enterContext(
            patch.object(
                triton,
                "get_interface_for_device",
                return_value=SimpleNamespace(device=lambda _: nullcontext()),
            )
        )
        self.benchmark = self.enterContext(
            patch.object(triton.benchmarker, "benchmark", return_value=1.25)
        )

    def test_combo_benchmarks_only_missing_partition(self):
        source = self.root / "producer" / PERF
        bundle.atomic_write(source, b"1.5 0.25")
        bundle.atomic_write(source.with_suffix(".py"), SOURCE)
        data, rejected = bundle.make_bundle(self.root / "producer", COMPATIBILITY)
        self.assertEqual(rejected, {})
        bundle.restore_bundle(data, self.root, COMPATIBILITY)
        missing = self.path.with_name("c" + "e" * 51 + ".py")
        bundle.atomic_write(missing, b"second partition")
        first = SimpleNamespace(__file__=self.module.__file__)
        self.module.__file__ = str(missing)
        partitions = [
            ("first", None, [Mock(), Mock()]),
            ("second", None, [Mock(), Mock()]),
        ]
        for _, _, group in partitions:
            for node in group:
                node.get_nodes.return_value = [node]
        self.benchmark.side_effect = [2.0, 0.5]
        with (
            patch.object(
                self.scheduler, "generate_combo_kernel_code", return_value=partitions
            ),
            patch.object(PyCodeCache, "load", side_effect=[first, self.module]),
            patch("torch.accelerator.empty_cache"),
        ):
            result = self.scheduler.benchmark_combo_kernel([], {})
        self.assertEqual(result, (3.5, 0.75, [first.__file__, str(missing)]))
        self.module.get_args.assert_called_once()
        self.assertEqual(self.benchmark.call_count, 2)


if __name__ == "__main__":
    run_tests()
