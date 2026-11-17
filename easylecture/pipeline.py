import copy
from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import time
from pathlib import Path

from . import media
from .reconstruct import reconstruct, scene_context
from .storage import digest, key, stage, write
from .transcript import transcribe
from .vision import Config, analyze
from .pages import build_pages, capture_opencv_observations, observations
from .page_restore import restore_pages


def process(video, root, config=None, subtitles=None, model=None, language=None,
            allow_download=False, make_playback=False, progress=None, source_name=None, rerun=(), ocr_language=None,
            analysis_mode="fast", diagnostic_reconstruction=True):
    root, video = Path(root).resolve(), Path(video).resolve()
    config = (config or Config()).validate()
    if analysis_mode not in ("fast", "deep"):
        raise ValueError("판서 분석 모드를 확인하세요")
    ink_signature = None
    observation_options = {}
    if analysis_mode == "deep":
        from importlib.metadata import version
        import cv2
        from . import lecturenet
        from .vision import crop

        checkpoint = lecturenet.require_checkpoint()
        checkpoint_hash = digest(checkpoint)
        if checkpoint_hash != lecturenet.CHECKPOINT_SHA256:
            raise ValueError("LectureNet 모델을 다시 준비하세요: easylecture lecturenet-model")
        ink_signature = dict(name="FCN-LectureNet V34", sha256=checkpoint_hash,
                             adapter_sha256=digest(Path(lecturenet.__file__)),
                             torch_version=version("torch"), device="cpu")
        engine = None

        def observe_ink(image, shape):
            nonlocal engine
            if engine is None:
                engine = lecturenet.LectureNet(checkpoint, device="cpu")
            mask = crop(engine(image).astype("uint8"), config.roi)
            return cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)

        observation_options = dict(ink_observation=observe_ink, ink_signature=ink_signature)
    person_model = os.environ.get('EASYLECTURE_PERSON_MODEL')
    person_url = os.environ.get('EASYLECTURE_PERSON_URL')
    scene_key = []
    detector = None
    if config.reconstruction and (person_model or person_url):
        if person_url:
            from .gpu_client import RemotePerson
            detector = RemotePerson(person_url)
            person_identity = dict(remote_person=detector.identity,
                                   client_sha256=digest(Path(__file__).with_name('gpu_client.py')))
        else:
            person_identity = dict(person_model_sha256=digest(Path(person_model).expanduser()),
                                   adapter_sha256=digest(Path(__file__).with_name('person_segmentation.py')))
        scene_key = [dict(person_identity, observation_version='post-selection-person-verification-2',
                          recovery_sha256=digest(Path(__file__).with_name('scene_recovery.py')))]
        from collections import OrderedDict
        import hashlib
        import numpy as np

        person_cache = OrderedDict()
        person_cache_limit = 64

        def detect_person(image):
            nonlocal detector
            signature = hashlib.blake2b(np.ascontiguousarray(image), digest_size=16).digest()
            cached = person_cache.get(signature)
            if cached is not None:
                person_cache.move_to_end(signature)
                packed, shape = cached
                return np.unpackbits(packed, count=shape[0] * shape[1]).reshape(shape).astype(bool)
            if detector is None:
                from .person_segmentation import Yolo
                detector = Yolo(Path(person_model).expanduser())
            mask = np.asarray(detector(image), dtype=bool)
            person_cache[signature] = (np.packbits(mask), mask.shape)
            if len(person_cache) > person_cache_limit:
                person_cache.popitem(last=False)
            return mask

    root.mkdir(parents=True, exist_ok=True)
    def report(message):
        if progress:
            progress(message)
    started = time.monotonic()
    timings = {}
    def run_stage(stage_root, name, fingerprint, compute, **kwargs):
        begin = time.monotonic()
        computed = False
        def measured(folder):
            nonlocal computed
            computed = True
            return compute(folder)
        try:
            return stage(stage_root, name, fingerprint, measured, **kwargs)
        finally:
            timings[name] = dict(elapsed_seconds=round(time.monotonic()-begin, 3), cache_hit=not computed,
                                 started_at_seconds=round(begin-started, 3),
                                 finished_at_seconds=round(time.monotonic()-started, 3))
    report("입력 확인")
    fingerprint = digest(video)
    meta = media.probe(video)
    # Own one immutable source copy. Refuse an output directory holding another input.
    from .storage import read
    source_manifest = root / "source.json"
    if source_manifest.exists() and read(source_manifest)["sha256"] != fingerprint:
        raise ValueError("출력 폴더에 다른 영상이 있습니다. 새 폴더를 지정하세요")
    source = root / ("source"+video.suffix.lower())
    if video != source:
        temp = source.with_name(source.name+".tmp")
        shutil.copyfile(video, temp)
        temp.replace(source)
    title = source_name or (read(source_manifest)["name"] if source_manifest.exists() else video.name)
    write(source_manifest, dict(sha256=fingerprint, name=title, path=source.name))
    flags = ["fixed_camera_and_board_roi_require_review", "sampling_can_miss_short_lived_writing", "persistence_can_miss_short_lived_writing"]
    if meta["height"] < 720:
        flags.append("input_below_720p")
    def run_transcript():
        begin = time.monotonic()
        try:
            value = transcribe(root, source, fingerprint, Path(subtitles) if subtitles else None,
                               model, language, local_only=not allow_download, force="transcript" in rerun)
        except Exception as exc:
            value = dict(status="failed", origin="subtitles" if subtitles else "faster-whisper",
                         segments=[], message=f"{type(exc).__name__}: {exc}")
        return value, dict(elapsed_seconds=round(time.monotonic()-begin, 3), status=value['status'],
                           started_at_seconds=round(begin-started, 3),
                           finished_at_seconds=round(time.monotonic()-started, 3))

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="speech") as speech_pool, \
         ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr") as ocr_pool:
        transcript_future = speech_pool.submit(run_transcript)
        transcript = dict(status="running", segments=[])
        report("원본 해상도 프레임 추출 (캐시 확인)")
        timings["input"] = dict(elapsed_seconds=round(time.monotonic()-started, 3), cache_hit=False)
        visual_error = None
        try:
            frames = run_stage(root, "decode", [fingerprint, config.sample_seconds],
                           lambda folder: media.extract(source, root, folder, config.sample_seconds), force="decode" in rerun)
        except Exception as exc:
            frames = []
            visual_error = f"{type(exc).__name__}: {exc}"
            flags.append("video_decode_failed")
        report("판서 변화 분석")
        analysis_config = config.json()
        analysis_config.pop("reconstruction")
        analysis_config.pop("tile_size")
        try:
            analyzed = run_stage(root, "analysis", [fingerprint, analysis_config],
                             lambda folder: analyze(root, frames, config, meta["duration"],
                                 capture_observation=capture_opencv_observations(root, frames, config)),
                             force="analysis" in rerun)
        except Exception as exc:
            visual_error = f"{type(exc).__name__}: {exc}"
            flags.append("board_analysis_failed_original_frames_retained")
            analyzed = dict(metrics=[], states=[dict(id=f"b{i:05d}", scene=i, start=f["time"],
                end=frames[i+1]["time"] if i+1 < len(frames) else meta["duration"],
                source_frame_ids=[f["id"]], selected_frame_id=f["id"], selection_reason="analysis_failure_original",
                boundary_reason="analysis_failure", quality_flags=["unconfirmed_change"], transcript_ids=[])
                for i, f in enumerate(frames)])
        states = copy.deepcopy(analyzed["states"])
        report("누적 판서 구간과 완성 원본 선정")
        mode_key = [ink_signature] if ink_signature is not None else []
        page_scene_key = scene_key if (scene_key and config.reconstruction) else []
        page_analysis = run_stage(root, "pages", [fingerprint, analysis_config, *mode_key, *page_scene_key],
            lambda folder: build_pages(root, folder, frames, config, meta["duration"], analyzed["metrics"], report,
                                       person_detector=detect_person if (scene_key and config.reconstruction) else None,
                                       **observation_options),
            force="pages" in rerun)
        pages = copy.deepcopy(page_analysis["pages"])
        ocr_tasks = {}

        def run_ocr(partial_manifest):
            from .ocr import OCRConfig, recognize_pages
            begin = time.monotonic()
            try:
                value = recognize_pages(root, partial_manifest, OCRConfig(language=ocr_language),
                                        force="ocr" in rerun)
            except Exception as exc:
                value = dict(status="failed", language=ocr_language, pages=[],
                             message=f"{type(exc).__name__}: {exc}")
            return value, dict(started_at_seconds=round(begin-started, 3),
                               finished_at_seconds=round(time.monotonic()-started, 3),
                               elapsed_seconds=round(time.monotonic()-begin, 3))

        def page_ready(page, restoration):
            if ocr_language and page['id'] not in ocr_tasks:
                partial = dict(source_frames=frames, board_pages=[page], config=config.json(),
                               page_reconstructions=[restoration],
                               page_reconstruction_status='complete' if config.reconstruction else 'disabled')
                ocr_tasks[page['id']] = ocr_pool.submit(run_ocr, partial)

        by_id = {f["id"]: f for f in frames}
        def restore(folder):
            results = []
            contexts = scene_context(root, folder, states, by_id, config) if config.reconstruction else {}
            for number, s in enumerate(states, 1):
                checkpoint = folder / (s["id"]+".result.json")
                if checkpoint.exists():
                    results.append(read(checkpoint))
                    if number % 25 == 0 or number == len(states):
                        report(f"판서 복원 {number}/{len(states)} (캐시 포함)")
                    continue
                try:
                    results.append(reconstruct(root, folder, s, by_id, config, context=contexts.get(s["scene"])))
                except Exception as exc:
                    results.append(dict(id="r"+s["id"][1:], board_state_id=s["id"], status="fallback",
                                        image=by_id[s["selected_frame_id"]]["image"],
                                        source_frame_ids=[s["selected_frame_id"]], provenance=None,
                                        quality_flags=["reconstruction_failed", str(exc)], coverage=None))
                write(checkpoint, results[-1])
                if number % 25 == 0 or number == len(states):
                    report(f"판서 복원 {number}/{len(states)}")
            return results
        if diagnostic_reconstruction or "reconstruction" in rerun:
            report("중간 판서 진단용 복원")
            reconstructions = run_stage(root, "reconstruction", [fingerprint, config.json(), analyzed["states"]], restore,
                                        force="reconstruction" in rerun)
        else:
            reconstructions = []
            timings["reconstruction"] = dict(elapsed_seconds=0.0, cache_hit=False, status="skipped")
        report("판서 후보 AI 검증·재탐색·복원" if scene_key else "누적 판서 복원")
        def restore_accumulated(folder):
            options = dict(page_ready=page_ready)
            if scene_key and config.reconstruction:
                from .pages import opencv_feature_reader
                options['scene_detector'] = detect_person
                options['feature_observation'] = opencv_feature_reader(root, frames, config, ink_signature=ink_signature)
            elif ink_signature is not None and config.reconstruction and pages:
                import numpy as np

                data = observations(root, folder, frames, config, **observation_options)
                indices = {frame["id"]: index for index, frame in enumerate(frames)}

                def cached_ink(frame_id, _image, shape):
                    return np.unpackbits(data["ink"][indices[frame_id]], count=shape[0] * shape[1]).reshape(shape).astype(bool)

                options["ink_observation"] = cached_ink
            return restore_pages(root,folder,pages,frames,config,page_analysis.get('policy'),states,report, **options)

        page_reconstructions=run_stage(root,"page-restoration",[fingerprint,config.json(),pages,page_analysis.get('policy'),analyzed['states'], *mode_key, *scene_key],
            restore_accumulated,
            force='page-restoration' in rerun)
        for page, restoration in zip(pages, page_reconstructions):
            page_ready(page, restoration)
        playback_path = source.name
        if make_playback or not media.browser_compatible(meta, source.suffix):
            report("브라우저 재생용 영상 변환")
            def convert(folder):
                dest = folder / "playback.mp4"
                media.playback(source, dest)
                return dict(path=dest.relative_to(root).as_posix())
            try:
                playback_path = run_stage(root, "playback", fingerprint, convert, force="playback" in rerun)["path"]
            except Exception:
                flags.append("playback_conversion_failed_original_available")
        result = dict(schema_version=1, product_version="V1.1", analysis_mode=analysis_mode,
                      ink_model=ink_signature, person_model=scene_key[0] if scene_key else None, source=dict(name=title, path=source.name, sha256=fingerprint, **meta),
                      playback=playback_path, config=config.json(), source_frames=frames,
                      primary_output="board_pages", page_reconstruction_status="complete" if config.reconstruction else "disabled",
                      page_reconstructions=page_reconstructions,
                      board_pages=pages, page_policy=page_analysis.get("policy"), page_events=page_analysis["events"],
                      board_states=states, selected_frames=[dict(board_state_id=s["id"],
                         source_frame_id=s["selected_frame_id"], reason=s["selection_reason"],
                         alternatives=s.get("selection_candidates", [])) for s in states],
                      reconstructed_boards=reconstructions, transcript=transcript,
                      quality_flags=flags, analysis_metrics=analyzed["metrics"],
                      elapsed_seconds=round(time.monotonic()-started, 3),
                      future_annotations=[], temporal_links_only=True, visual_error=visual_error)
        write(root / "manifest.json", result)
        if ocr_language:
            report("판서별 OCR 결과 수집")
            if not ocr_tasks:
                ocr_tasks['empty'] = ocr_pool.submit(run_ocr, result)
            batches = [future.result() for future in ocr_tasks.values()]
            first = min(timing['started_at_seconds'] for _, timing in batches)
            last = max(timing['finished_at_seconds'] for _, timing in batches)
            failed = next((value for value, _ in batches if value['status'] == 'failed'), None)
            if failed:
                result['ocr'] = failed
            else:
                result['ocr'] = dict(batches[0][0],
                    pages=[page for value, _ in batches for page in value['pages']],
                    elapsed_seconds=round(last-first, 3),
                    cache_hits=sum(value.get('cache_hits', 0) for value, _ in batches),
                    inference_pages=sum(value.get('inference_pages', 0) for value, _ in batches))
                counts = {}
                for value, _ in batches:
                    for name, count in value.get('runtime_counts', {}).items():
                        counts[name] = counts.get(name, 0) + count
                result['ocr']['runtime_counts'] = counts
            timings['ocr'] = dict(elapsed_seconds=round(last-first, 3),
                started_at_seconds=first, finished_at_seconds=last,
                compute_seconds=round(sum(timing['elapsed_seconds'] for _, timing in batches), 3),
                status=result['ocr']['status'], cache_hits=result['ocr'].get('cache_hits', 0),
                batches=[dict(page_id=page_id, **timing) for page_id, (_, timing) in zip(ocr_tasks, batches)])
        if not transcript_future.done():
            report("음성 전사 완료 대기")
        transcript, timings['transcript'] = transcript_future.result()
        if transcript['status'] == 'failed':
            flags.append('transcript_failed')
        result['transcript'] = transcript
        # Transcript links are attached after both independent processing paths finish.
        for item in states + pages:
            item['transcript_ids'] = [segment['id'] for segment in transcript['segments']
                if segment['end'] > item['start'] and segment['start'] < item['end']]
        result.update(timings=timings, elapsed_seconds=round(time.monotonic()-started, 3),
                      elapsed_scope="video_input_through_transcript_and_ocr_excluding_final_manifest_write")
        write(root / "manifest.json", result)
        report("완료")
        return result
