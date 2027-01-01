# ComfyUI-UtilsCollection

A collection of ComfyUI nodes for modern text and multimodal conditioning, image and mask processing, prompt presets, workflow parameters, loading, and general utilities. The encoder nodes track current ComfyUI Core behavior while retaining compatible legacy node IDs where practical.

## Available nodes

The list below uses the canonical node IDs. Deprecated compatibility aliases remain registered for existing workflows but are not duplicated here.

### Whisper audio transcription

Whisper transcription requires `tiktoken` (included in `requirements.txt`). Without it, the collection still loads and non-Whisper nodes remain available; attempting transcription gives an installation error. Install it in ComfyUI's Python environment and restart ComfyUI to enable Whisper.

- `UC_WhisperLoader`
- `UC_WhisperTranscribe`

`UC_WhisperLoader` loads tiny, base (default), small, medium, large-v2, or large-v3 safetensors from the registered `whisper` model directories. If missing, executing the loader downloads only the selected model from `silveroxides/ComfyUI-UtilsCollection-Models/audio/whisper` into `models/whisper`. Existing configured directories retain priority; invalid checkpoints raise an error rather than being replaced.

`UC_WhisperTranscribe` takes the loaded model and ComfyUI `AUDIO`. Choose transcription (default) or translation to English, with automatic spoken-language detection or a language code, optional `word_timestamps` and `timestamp_format`, and advanced silence and hallucination suppression controls (`silence_filter`, `no_speech_threshold`, `hallucination_silence_threshold`, and `condition_on_previous_text=False`). Stereo/multichannel audio is downmixed to mono and resampled to 16 kHz. Full recordings are processed in timestamp-aware windows, trimming leading/trailing silence and skipping silent gaps when `silence_filter` is enabled.

Outputs are aligned ComfyUI lists: transcript text, a JSON array of `{start, end, text}` segments (including per-word `{word, start, end, probability}` entries when `word_timestamps` is enabled), a spoken-language code, and `formatted_transcription` phrase lines labeled with `[start–end]` timestamps in the chosen `timestamp_format` per recording. Times are seconds from the start of each recording, not each processing window. With an explicit language, the language output reports that selection. Translation text is English, not the selected source language.

Native inference uses ComfyUI model management and attention, UEL safetensors loading, and `tiktoken`; it does not import `openai-whisper` or the local reference checkout. Diarization and SRT/VTT subtitle export are not included. A language unavailable in a checkpoint is rejected explicitly.

### Text encoding and conditioning

- `UC_TextEncodeSystemPrompt`
- `UC_TextEncodeLtxv2SystemPrompt`
- `UC_WeightedTextEncodeSystemPrompt`
- `UC_TextEncodeSystemEditAdvanced`
- `UC_TextEncodeGemmaSystemEditAdvanced`
- `UC_AdvancedVisualConditioningEncode`
- `UC_AdvancedMiniMaxH3ImageToVideo`
- `UC_AdvancedMiniMaxH3RefMediaImageToVideo`
- `UC_MiniMaxH3ReferenceMedia`
- `UC_VisualFusionImages`
- `UC_MiniMaxH3ClipContinuationEncoder`
- `UC_MiniMaxH3ClipContinuationSave`
- `UC_MiniMaxH3ClipContinuationLoad`
- `UC_MiniMaxH3ClipContinuationUnpack`
- `UC_MiniMaxH3ClipContinuationTrim`
- `UC_MiniMaxH3ClipContinuationAccumulate`
- `UC_H3RefVideoSegments`
- `UC_UnifiedNoise`
- `UC_MiniMaxH3BasePromptBuilder`
- `UC_MiniMaxH3DynamicPromptBuilder`
- `UC_MiniMaxH3JSONToPrompt`
- `UC_MiniMaxH3VLMGuide`
- `UC_MiniMaxH3VLMFrameGuide`
- `UC_MiniMaxH3MediaConfig`
- `UC_MiniMaxH3RefExtract`
- `UC_MiniMaxH3AudioRefExtract`
- `UC_MiniMaxH3RefLoad`
- `UC_MiniMaxH3RefSave`
- `UC_MiniMaxH3RefApply`
- `UC_AdvancedVisConEncoder`
- `UC_VisualConsensusConfiguration`
- `UC_AdvancedConsensusConfiguration`
- `UC_VLMInputEmbeds`
- `UC_Krea2TokenAttentionWeight`
- `UC_AttentionBiasTextEncode`
- `UC_TextConsensusBlendConfig`
- `UC_VisualFusionConfig`
- `UC_ConditioningConsensusBlend`
- `UC_MiniMaxH3ClipProjectionPatcher`
- `UC_EncoderNodesGuide`

#### MiniMax H3 experiments

All MiniMax H3 image-to-video encoders preserve joint Qwen encoding regardless of enable_caching. Enabled modes cache complete joint encoded results; changing their prompt or media invalidates those results. Image/video modes select matching VAE outputs; all also includes audio VAE outputs. Raw vision, DeepStack, and pre-Qwen tokens are never saved. Guide retains its established independent encoding and caches in images_only and all. Entries use UnifiedEfficientLoader under ComfyUI temporary storage.

`UC_MiniMaxH3MediaConfig` ("H3 Video Configurator") optionally fuses offset video frame samples within the normal video token budget across all MiniMax H3 encoders when `temporal_fusion_mode` is set to `conds_fusion` or `token_fusion` with `temporal_density` above 1 (`off` or density 1 keeps normal single-pass sampling). `consensus` uses optional `text_blend_config` from `UC_TextConsensusBlendConfig`; `spatial` uses optional `visual_fusion_config` from `UC_VisualFusionConfig`.

`UC_AdvancedMiniMaxH3RefMediaImageToVideo` adds an optional `target_audio` input. Connect `target_audio` (with `audio_vae` connected) to lock the provided audio frames into the output audio stream while leaving any unprovided tail unmasked for generation. For intermediate keyframes, use ComfyUI Core `MiniMaxH3AddGuide`; for clean clip continuation from a prior clip's ending, use `UC_MiniMaxH3ClipContinuationEncoder`.

`UC_MiniMaxH3KeyframeUntil` patches a MiniMax H3 model to turn off keyframe guidance (`first_frame` and `last_frame`) once noise drops below `until` (default `0.9`), so later denoising steps follow your prompt and reference media more freely. Lower `until` to hold keyframes longer; `0.0` keeps keyframes active through the end, and `1.0` turns keyframes off immediately (from step 0 / `sigma=1.0`). Place `UC_MiniMaxH3KeyframeUntil` after `UC_MiniMaxH3RadialAttentionConfig` and `UC_MiniMaxH3DiffusionCache` in the model chain.

`UC_MiniMaxH3VLMGuide` inserts an independently encoded timestamp/image block before the prompt in compatible H3 conditioning. `UC_MiniMaxH3VLMFrameGuide` is its frame-indexed child node using zero-based indexing (0 is first frame, 1 is second frame, -1 is last frame) at 24 fps, accepting an optional AV latent to resolve negative frame indices when conditioning lacks frame-count metadata. Chained guides retain insertion order. This experiment does not re-encode the original prompt jointly with the guide.

`UC_MiniMaxH3FirstFrameReferences`, `UC_AdvancedMiniMaxH3ImageToVideoCombined`, and `UC_AdvMiniMaxH3ImageToVideoCombinedTokenFusion` were removed. Workflows using these IDs report missing nodes; no aliases or migration are provided.

**MiniMax H3 Clip Continuation** saves decoded RGB tail frames and optional matching audio from clip 1 into slot `1`. Load slot `0` for clip 1 (no context), then Load slot `1` when generating clip 2. Keep one identical `filename_prefix` on both nodes. For each later clip, Load the prior slot and Save the current slot: `1→2`, `2→3`, and so on. Connect Load `continuation_media` to Clip Continuation Encoder. A video VAE and, when saved audio exists, an audio VAE are required. Tail frame 0 is a native guide and the appended Qwen Picture explicitly anchored at 00.00s. Interior tail frames are Qwen-only Video context; the final tail frame remains a native guide. Saved audio is native-only at target frame 0. Do not wire Save `path` to Load.

For an unchanged reference-video timeline, select **temporal fusion** on Clip Continuation Load. The encoder fuses saved interior frames with reference-video Qwen blocks at the same target times using the existing temporal consensus path, rather than replacing or prepending the reference. A 22-frame tail supplies 20 interior-frame alternatives; its two endpoint guides and first-frame Picture remain separate. Prompt text, reference timestamps, and requested output length are preserved. This requires an additional Qwen encoding lane and also works alongside picture fusion. `replace` and `prepend` remain available with their existing Qwen semantics and default; ordinary native reference-video guides are retained in all modes. No mode is selected automatically.

Clip Continuation Accumulate searches both the preceding output's ending and the new clip's beginning, bounded independently by `maximum_overlap_frames`. Saved `continuation_media` pixels provide supporting temporal evidence; they need not equal decoded pixels and do not shorten either search window. Sequences contain at least two frames and pass an aggregate visual threshold, so an imperfect frame need not split a match. Usable audio contributes to ranking; silent, short, incomplete, or unavailable audio is neutral. The splice minimizes visual seam discrepancy, then audio discrepancy, with central placement only as a tie-breaker. Both video and audio are trimmed at the selected positions.

The console reports cuts and explains unchanged joins. Weak saved context is reported and actual-clip evidence remains usable. Unresolved competing offsets leave both clips unchanged with a warning. Visual scoring uses mean dHash similarity and a 70/30 RGB-motion score; usable audio uses the existing 60/40 visual-audio weighting. Alignment assumes 24 fps without time stretching or dropped-frame repair. Existing matching helpers remain available. Larger search windows increase runtime; synthetic tests do not establish generated-video quality.

H3 Reference Video Components supports indexed extraction: set `segment_count` to `N`, then select `segment_index` from `0` through `N-1`. This divides the whole source on a shared 24-fps timeline and overrides manual duration/start controls. Segment boundaries do not drift through repeated H3 rounding. Required output padding holds the segment's last frame and adds silence; the preview reports padding separately. Set the count to `0` for existing manual behavior.

#### MiniMax H3 Ref

**MiniMax H3 Ref Extract** fuses an `IMAGE` batch into one image reference. Each image is VAE-encoded separately, then the latents are averaged into one frame before optional pooling/refinement. The default pooled mode reduces the fused VAE grid; encode keeps one full-resolution fused frame. Connect a MiniMax H3 Qwen3-VL CLIP to independently encode each image and average matching sections into one fixed-length Qwen section. This saves one ref and applies one native block plus one Qwen section regardless of batch count; averaging can lose details unique to individual views. Select `video` only when the ordered batch is one 24 fps clip; the clip needs at least five frames. Qwen Picture/Video number defaults to 17; choose distinct numbers for refs extracted in separate runs. Video keeps relative frame times and samples at 2 fps. **MiniMax H3 Audio Ref Extract** creates an independent audio reference with a matching H3 audio VAE. Compression reduces native reference token cost but loses detail; refined compression optimizes the compressed latent and does not train a model.

Use **MiniMax H3 Ref Save** under `ComfyUI/models/minimax_h3_refs`. Its `separate` layout writes one `.safetensors` per connected ref; `bundle` writes all connected image, video, and audio refs into one file. **MiniMax H3 Ref Load** returns every member of a bundle, preserving order, and also accepts original RefMod version-5 bundles. Bundling changes file placement, not the number of ref blocks at sampling. **MiniMax H3 Ref Apply** appends saved or newly extracted native refs to existing MiniMax H3 conditioning. When a ref includes stored Qwen conditioning, Apply also inserts its embeddings before the prompt, in connected ref order. The base conditioning must carry the H3 VLM layout metadata produced by this package's H3 encoder. Ref info shows each saved Picture/Video number for prompt text. Apply rejects duplicate numbers of the same media type among connected refs. `minimax_refs` counts VAE blocks, not all media already encoded by Qwen, so choose numbers above any labels used in base conditioning. Stored embeddings reflect the CLIP model and patches used at extraction; independent encoding is experimental and does not reproduce one joint Ref2VA Qwen pass. No model patcher or sampler wrapper is needed, and refs do not add learned trigger words or voice-cloning guarantees.

Ref Save is an output node, so extraction can run without a sampler. Save uses the original `refmod_meta` file header. Load accepts original-format references and earlier files saved here with `ref_meta`; the shorter node names do not change file compatibility. Each Qwen-enabled member carries embedding and tag tensors alongside its latent. Earlier label-free Qwen refs remain usable; Qwen refs with the retired timestamp or fixed number-one presentation must be re-extracted before Apply. Saved descriptions and settings are retained as metadata, not automatically applied as controls.

Refs are applied independently in socket order. `retention` controls detail retained in newly supplied native refs; zero omits their stored Qwen conditioning too. Positive retention leaves stored Qwen embeddings unchanged. It is not attention strength or a denoising curve. `max_ref_tokens` rejects excess native reference tokens instead of silently resizing or dropping refs; Qwen token counts appear separately in ref info.

Custom merging, time-varying reference curves, synchronized audio/video identity binding, and library or preview UI are future work. Use the original reference-node package if you need its package-specific behavior.

#### MiniMax H3 CLIP projection models

`UC_MiniMaxH3ClipProjectionPatcher` projects a Qwen3-VL 4B or 8B text encoder into MiniMax H3's 32B conditioning space. Load the encoder with Core's **Load CLIP** node using type `minimax`, then connect it to the projection patcher.

Download one projection matching the encoder size into `ComfyUI/models/clip_projections/`:

- [Qwen3-VL 4B v3.1](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3/blob/main/mmh3-4b-ClipProj-v3.1.safetensors)
- [Qwen3-VL 4B v3.1 with residual MLP](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3/blob/main/mmh3-4b-ClipProj-v3.1-mlp.safetensors)
- [Qwen3-VL 8B v3.1](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3/blob/main/mmh3-8b-ClipProj-v3.1.safetensors)
- [Qwen3-VL 8B v3.1 with residual MLP](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3/blob/main/mmh3-8b-ClipProj-v3.1-mlp.safetensors)

Only one projection is used at a time. The control and `obsolete/` files in the model repository are not normal generation models.

#### UC_AdvancedMiniMaxH3ImageToVideo: Qwen-only 1024 VLM example

The optional H3 Video Configurator controls separate Picture and Video timestamp syntax. Configured Video timestamps map one-to-one to already-selected images; without them, the Video input is a full 24 fps batch using ComfyUI Core H3 sampling, syntax, and native conditioning. `vlm_resolution` controls Picture token detail while `vlm_video_resolution` independently controls Video token detail. Video blocks remain outside Picture fusion. Audio and its MiniMax H3 audio VAE connect directly to each advanced main node and produce a standalone native audio reference plus Qwen Audio label.

[Workflow JSON](workflows/UC_AdvancedMiniMaxH3ImageToVideo/QwenOnly_8Image_1024VLM_Workflow.json) | [API workflow JSON](workflows/UC_AdvancedMiniMaxH3ImageToVideo/QwenOnly_8Image_1024VLM_API.json) | [Workflow overview](workflows/UC_AdvancedMiniMaxH3ImageToVideo/QwenOnly_8Image_1024VLM_Overview.png) | [Reference images](https://github.com/silveroxides/ComfyUI-UtilsCollection/releases/download/advanced-minimax-h3-qwen-only-assets-v1/UC_AdvancedMiniMaxH3ImageToVideo_QwenOnly_8Image_1024VLM_References.zip) | [Turbo LoRA used](https://huggingface.co/silveroxides/MiniMax-H3_tests/blob/main/minimax_h3_fl2v_lightx2v_v0.1_dareties_v4_step600_comfy_fro.safetensors)

This example uses eight chronological storyboard frames as 1024-resolution Qwen3-VL/DeepStack references. The prompt associates each ordered `<Picture N>` entry with a target timestamp. With `ref_image_size` set to `none`, the images provide visual-token conditioning without VAE reference encoding.

The workflow demonstrates strong subject, composition, and approximate timeline control without a native reference video. Its eight images reproduced the main framing and progression of a 12.25-second source sequence in seven sampling steps on a 16 GB GPU. Picture timestamps are prompt instructions, not fixed frame anchors, so results remain stochastic.

Extract the separately hosted reference-image ZIP into `ComfyUI/input` before loading either workflow.

The workflow uses Core's **Create Video** and **Save Video** nodes and requires no other custom-node collection.

For headless use, start ComfyUI with its API reachable, extract the reference ZIP, then run:

```powershell
python workflows/UC_AdvancedMiniMaxH3ImageToVideo/run_api_workflow.py C:\path\to\reference-images
```

The standard-library runner uploads the eight images, substitutes the returned server filenames into the unchanged API workflow, queues it, waits for completion, and prints the saved-output metadata. Use `--server http://host:8188` for another ComfyUI server and `--seed N` to override the workflow seed.

<img src="workflows/UC_AdvancedMiniMaxH3ImageToVideo/QwenOnly_8Image_1024VLM_Overview.png" alt="UC Advanced MiniMax H3 Image to Video Qwen-only eight-image 1024 VLM workflow" width="1200">

#### Advanced visual consensus

`UC_AdvancedVisConEncoder` runs two sequential stages: it first constructs a
complete spatially fused conditioning independently at every selected VLM
resolution, then passes those complete conditionings through the same consensus
mathematics as `UC_ConditioningConsensusBlend`. Spatial fusion and consensus
are not alternatives and are never crossfaded.

`UC_AdvancedVisConEncoderTokenFusion` is the additive token-first alternative.
At each lane and resolution it fuses per-source visual and DeepStack tokens,
runs one conditioning encode, then applies the same complete-conditioning
consensus across resolution samples. The original node remains unchanged.

Use `UC_VisualConsensusConfiguration` to combine one complete
`UC_VisualFusionConfig` with one `UC_AdvancedConsensusConfiguration`. Fusion
method `off` disables the spatial stage; consensus preset `off` disables the
cross-resolution consensus stage. Advanced Consensus Configuration inherits
the complete Text Consensus Blend Configurator contract and adds
`resolution_samples` plus a 32-aligned `sample_offset`.

`block_size` is specific to block-interleave. `dither_ratio` and
`dither_secondary_pattern` are specific to random-dither. Advanced Consensus
Configuration exposes `resolution_samples` and `sample_offset`. Offset defaults
to `32` and supports `32` through `512` in 32-unit steps. The configured sample
count is exact, so `1` remains one
resolution sample regardless of visual-source or batch-lane count. Original VLM
resolution supports one sample but cannot construct adjacent resolution
variants.

A batch in the only connected image socket behaves like its images were
connected as separate visual sources. With multiple connected batched sockets,
equal indices form independent lanes, singleton sockets broadcast, and all
other batch lengths must match. Raw visual export uses the same spatial mask as
the base-resolution conditioning fusion.

### Image, mask, and compositing

- `UC_Image_Color_Noise`
- `UC_ExtractPrevalentColors`
- `UC_ModifyMask`
- `UC_SAM31CheckpointLoader`
- `UC_SAM3Detect`
- `UC_SAM3SegmentPicker`: Interactive SAM 3 / 3.1 object picker on a live canvas with optional automatic interior hole filling (`fill_holes`, on by default while skipping pixels owned by other detected objects) and edge-gap bridging (`close_radius`).
- `UC_YOLODetectorLoader`
- `UC_YOLODetect`
- `UC_DepthAnythingV3Loader`
- `UC_DepthAnythingV3`
- `UC_MaskToBoundingBox`
- `UC_ImageBlendByMask`
- `UC_ImagePad`
- `UC_NoHaloLoHaloDownscale`
- `UC_CropByMask`
- `UC_StagedLayerCrops`
- `UC_ImageCropMerge`
- `UC_ExtractMask`
- `UC_ExtractImage`
- `UC_ImageAndMaskResize`
- `UC_ResizeMask`
- `UC_BackgroundRemovalPreserveAlpha`
- `UC_FaceRemovalPreserveAlpha`
- `UC_UnifiedBackgroundReplace`
- `UC_StagedLayeredBackgroundComposite`
- `UC_StagedIndividualComposites`
- `UC_StagedLayeredBackgroundCompositeOptions`
- `UC_StagedMediaPipeFaceBackgroundComposite`
- `UC_StagedMediaPipeFaceOptions`
- `UC_LayeredBackgroundComposite`
- `UC_MediaPipeFaceCompositeOptions`
- `UC_MediaPipeFaceComposite`
- `UC_CreateBoundingBoxes`
- `UC_MOSSImageBBoxConvert`
- `UC_ListToImageBatch`
- `UC_ImageBatchToList`
- `UC_ImageBatchToBatchList`
- `UC_StitchImageGrid`
- `UC_ImageMatchProperties`
- `UC_ImageColorRestore`
- `UC_OpticalFlowComposite`
- `UC_ImageInwardEdgeFill`
- `UC_ImageIterativeStretchFill`
- `UC_TextOverlayNode`
- `UC_CompositeNodesGuide`
- `UC_LaMaInpaint`
- `UC_BatchedOpenPose`
- `UC_DWPoseEstimator`
- `UC_OverlayPoseKeypoints`
- `UC_AnimalPoseEstimator`
- `UC_DensePoseEstimator`
- `UC_LoadAudio`
- `UC_LoadVideo`
- `UC_LoadVideoPath`
- `UC_LoadVideoDirectory`
- `UC_SaveVideo`
- `UC_ConcatenateVideoList`
- `UC_ConcatenateAudioList`
- `UC_ListToAudioBatch`
- `UC_AudioBatchToList`
- `UC_MiniMaxH3ClipContinuationAccumulateList`
- `UC_MiniMaxH3ClipContinuationApply`
- `UC_MiniMaxH3ClipContinuationSampler`

`UC_BatchedOpenPose` batches video frames for body inference and person crops for hand/face inference. `UC_DWPoseEstimator` batches YOLOX frames and RTMPose person crops, including partial batches without padding. Both return `IMAGE` and `POSE_KEYPOINT`, use ComfyUI's selected device/model management, and expose a batch size to control VRAM use. These are independent eager implementations loaded through UEL; `comfyui_controlnet_aux`, Ultralytics, ONNX Runtime, MMPose, and TorchScript are not runtime dependencies. Speed and prediction parity need real-model validation.

Checkpoints belong in `ComfyUI/models/controlnet/preprocessors` (also discovered under additional `controlnet` roots registered through `folder_paths`). Executing a pose node downloads missing weights from the pack's HF repository through `huggingface_hub` and reuses existing local files. No model weights are stored in this node repository.

DWPose exposes separate detection and keypoint-confidence thresholds (both default to `0.3`). OpenPose exposes body (`0.1`), hand/face (`0.05`), limb affinity (`0.05`), limb support (`0.8`), minimum connected body parts (`4`), and minimum assembled body score (`0.4`). OpenPose preserves face-landmark slots when points are below threshold so temporal matching cannot shift landmark identities.

Both nodes share optional `temporal_filter`: it treats the input batch as ordered video frames and prunes individual unsupported keypoints before rendering and exporting, without removing person entries or interpolating replacement joints. Defaults inspect two frames on either side, require support from two neighbors where available, allow movement up to `0.1` of the person's box diagonal, and match person boxes at IoU `0.3`. Increase the distance allowance for faster motion; leave filtering disabled for unrelated still images. Matching spans processing-chunk boundaries.

| Node | Checkpoints | Path in `silveroxides/ComfyUI-UtilsCollection-Models` |
| --- | --- | --- |
| OpenPose | `openpose_body.safetensors`; `openpose_hand.safetensors` when hands enabled; `openpose_face.safetensors` when face enabled | `preprocessors/openpose/` |
| DWPose detector | `dwpose_yolox_l.safetensors` | `detectors/` |
| DWPose pose | `dwpose_ucoco_384.safetensors` | `preprocessors/dwpose/` |

`scripts/convert_pose_models_to_safetensors.py` converts the original trusted `.pth`/TorchScript sources, maps eager tensor names, and verifies shapes, dtypes, and tensor values before accepting the output. Runtime loaders accept the converted safetensors, not the original executable archives.

`UC_AnimalPoseEstimator` reuses YOLOX for COCO animal classes 14–23 and runs AP10K RTMPose crops in batches, returning `IMAGE` and AP10K `POSE_KEYPOINT` records. Detection, keypoint, NMS and temporal-filter controls are exposed. `UC_DensePoseEstimator` runs an eager R50-FPN backbone and ROI heads in batches, with Viridis/Parula rendering and exposed detection/NMS/proposal limits. DensePose uses torchvision's existing ROI/NMS operations, not Detectron2.

Additional files: `animalpose_ap10k_256.safetensors` under HF `preprocessors/animalpose/`, and `densepose_r50_fpn.safetensors` under `preprocessors/densepose/`; both install in the same local preprocessor model directory. Artifact conversion/loading is verified separately from numerical prediction parity and measured speed, which remain unverified for these ports.

`UC_YOLODetectorLoader` and `UC_YOLODetect` run converted YOLOv8 and YOLO11 detection and segmentation `.safetensors` models through UEL and ComfyUI model management without requiring external detector packages or unsafe `.pt` pickle loading. `UC_YOLODetectorLoader` outputs `BBOX_DETECTOR` and `SEGM_DETECTOR` objects, while `UC_YOLODetect` processes single images or video frame batches in `batch_size` chunks (including partial tail chunks without padding) with vectorized tensor letterboxing, on-device NMS/mask decoding, and optional cross-chunk `temporal_filter` (`temporal_radius`, `temporal_min_support`, `temporal_match_iou`), outputting `masks` (`MASK`, combined per frame or per detection) and `bboxes` (`BOUNDING_BOX`). Missing checkpoints download on execution from `silveroxides/ComfyUI-UtilsCollection-Models` (`yolo/segm/` for `face_yolov8m-seg_60.safetensors`, `person_yolov8m-seg.safetensors`, `skin_yolov8m-seg_400.safetensors`, and `hair_yolov8n-seg_60.safetensors` into `models/yolo/segm`; `yolo/bbox/` for `face_yolov8m.safetensors`, `hand_yolov8s.safetensors`, and `yolo11x-train28-best.safetensors` into `models/yolo/bbox`).

`UC_DepthAnythingV3Loader` and `UC_DepthAnythingV3` run converted Depth Anything V3 `.safetensors` models (`da3_small.safetensors`, `da3_base.safetensors`, `da3_large.safetensors`, and `da3mono_large.safetensors`) through UEL and ComfyUI model management without external packages (`xformers`, `omegaconf`, `addict`, `evo`, `e3nn`, or `gsplat`). `UC_DepthAnythingV3` processes single images, multi-view sets, or video frame batches in `batch_size` chunks (in `independent` or cross-view `multi_view` mode), returning `depth_image` (`IMAGE`), `depth_mask` (`MASK`), `confidence` (`MASK`), `sky_mask` (`MASK`), and `camera_poses` (`STRING` JSON). Normalized depth and disparity outputs support symmetric or independent lower- and upper-tail percentile clipping. Missing checkpoints download on execution from `silveroxides/ComfyUI-UtilsCollection-Models` (`depthanything3/`) into `models/depthanything3`.

For further models, use `MODEL_MIGRATION.md` and the shared `models/migrations.json` manifest/schema rather than inventing a new conversion/loading flow.

`UC_StagedLayeredBackgroundComposite` builds a scene from a background and ordered foreground sockets. Use `run_staging` to retain cutouts and populate the placement editor. Use `run_staged` to composite retained cutouts without loading models or evaluating foreground branches. Use `full_run` to restage and composite in one queue. `foreground_0` is the backmost layer. Retained cutouts are held in server memory and must be recreated after restarting ComfyUI.

`UC_StagedMediaPipeFaceBackgroundComposite` detects faces in each foreground and adds them as independently placeable layers. The background and face options nodes contain removal, extraction, feathering, and blend settings. `UC_StagedIndividualComposites` provides the same ordinary foreground staging editor but returns one full-background image, placement mask, and box per included foreground without stacking them. `UC_BackgroundRemovalPreserveAlpha` directly returns source-resolution RGBA images and their soft alpha masks; existing RGBA inputs keep their supplied alpha without model execution. `UC_FaceRemovalPreserveAlpha` returns expanded face crops as RGBA images with matching alpha masks and transparent padding for differently sized batched crops.

`UC_CreateBoundingBoxes` (**Create Bounding Boxes (Nodes 1.0)**) provides a Nodes 1.0 interactive bounding-box canvas editor that outputs `preview`, pixel-space `bboxes`, normalized `elements` (for `FLUX.3 Layout Prompt` and `Build JSON Prompt (Ideogram)`), and `moss_prompt` (a ready-to-encode MOSS-Image centered-pixel layout JSON prompt). Leaving `width` and `height` at `0` automatically uses the connected `background` image dimensions (`1024x1024` fallback when disconnected). Drag on the canvas (or press `+ Object Box` / `+ Text Box`) to create boxes, drag inside a box to move it, drag its 8 handles to resize it, reorder boxes from background to foreground, and assign descriptions, rendered text, and optional prompt colors via the docked `PaintColorPicker` panel (boxes default to outline-only so no unwanted colors are sent to the prompt unless explicitly set; right-click, Shift+click, or use `Clear color (outline only)` to clear). `UC_MOSSImageBBoxConvert` (**MOSS-Image BBox Coordinate Convert**) converts Gemini's `0` to `1000` layout JSON or `Create Bounding Boxes` `elements` directly into a ready-to-encode MOSS-Image centered-pixel layout JSON prompt.

`UC_LoadLaMaModel` loads Big LaMa `.safetensors` files from `ComfyUI/models/lama` through Unified Efficient Loader. Connect its `LAMA_MODEL` output to `UC_LaMaInpaint`. Device choices include ComfyUI's default device, CPU, and every visible GPU. Models are never downloaded automatically. Download [Big LaMa](https://huggingface.co/silveroxides/ComfyUI-UtilsCollection-Models/blob/main/big-lama/big-lama.safetensors) or [Anime/Manga Big LaMa](https://huggingface.co/silveroxides/ComfyUI-UtilsCollection-Models/blob/main/big-lama/anime-manga-big-lama.safetensors), then place the selected file in `ComfyUI/models/lama`.

Each staged foreground (including detected faces) supports **Brush** and **Text** in its right-click menu after staging. Additions use the foreground's rectangular canvas, including transparent pixels, and follow its transforms. Brush erasing leaves the original foreground and text untouched. Text is one editable multiline block; click the foreground in Text mode to position it. **Show Brush/Text** controls preview and output visibility independently of editing. **Reset Brush/Text** clears only that content; placement Reset preserves both. Additions stay attached to the same foreground socket when its source changes.

Brush/text PNGs save automatically to ComfyUI input storage; queueing waits for saves. Keep those PNGs when moving workflows. Text stays editable in workflow data, while its saved PNG preserves appearance during backend execution. Tool-local Undo/Redo history lasts for the current editor session.

The Brush panel's **Object Eraser** removes original foreground pixels without altering text. Brush opacity and hardness control erasure strength and edges. Undo/Redo covers painting and object erasures in order; **Reset Brush** restores the original foreground and clears painted content. **Show Brush** also controls whether object erasures apply.

The left sidebar stays visible and shows the selected foreground's context actions when no drawing tool is active. Brush and text share an HSL color picker below their controls. Hold numeric or layer-order arrows to repeat changes; releasing stops the repeat.

### Staged compositor example

[Workflow JSON](workflows/CompositorExampleWorkflow.json) | [Workflow overview](workflows/CompositorExampleWorkflow.jpg) | [Source assets](workflow_assets/)

<img src="workflows/CompositorExampleWorkflow.jpg" alt="Staged MediaPipe face background compositor workflow" width="1200">

### Resolution and workflow parameters

- `UC_AdjustedResolutionParameters`
- `UC_ResolutionSelectorExtended`
- `UC_VideoResolutionSelector`
- `UC_H3VideoDuration`
- `UC_H3Megapixels`
- `UC_VideoResolutionAndLengthPicker`
- `UC_ImageScaleAndResolutionPicker`
- `UC_SwitchInverseNode`
- `UC_SoftSwitchInverseNode`
- `UC_IntegerRangeRandom`
- `UC_RandInt`
- `UC_StaticInt`
- `UC_StaticFloat`
- `UC_RandIntRange`
- `UC_ColorConvertNode`
- `UC_SeedCluster`
- `UC_ExtractBoundingBox`
- `UC_AdjustBoundingBox`
- `UC_Ideogram4BoundingBoxCrop`
- `UC_Ideogram4DebannerPatch`
- `UC_HighResolutionTileSplit`
- `UC_HighResolutionTileAccumulator`
- `UC_HighResolutionTilingGuide`

### Prompt presets

- `UC_SystemMessagePresets`
- `UC_SystemMessageVideoPresets`
- `UC_InstructPromptPresets`
- `UC_InstructPromptVideoPresets`
- `UC_BonusPromptPresets`
- `UC_BonusPromptVideoPresets`
- `UC_EditTargetPresets`
- `UC_EditTargetVideoPresets`
- `UC_EditOpPresets`
- `UC_EditOpVideoPresets`
- `UC_CameraShotPresets`
- `UC_CameraShotVideoPresets`
- `UC_VLMSysInstrPresets`
- `UC_VLMSysInstrPresetsExperimental`
- `UC_VLMSysInstrLegacyPresets`
- `UC_VLMSysInstrMotionPresets`
- `UC_VLMSysQueryAddPresets`
- `UC_VLMSysQueryRawPresets`
- `UC_VLMSysInstrAdvPresets`
- `UC_VLMSysInstrAdvPresetsExperimental`
- `UC_VLMSysInstrAdvMotionPresets`
- `UC_MOSSVLMSchemaPresets`
- `UC_ImageLayoutJSONToFormat`
- `UC_MiniMaxH3VLMSysInstrPresets`
- `UC_MiniMaxH3VLMSysInstrPresetsExperimental`
- `UC_MiniMaxH3VLMSysInstrAdvPresets`
- `UC_MiniMaxH3VLMSysInstrAdvPresetsExperimental`
- `UC_MiniMaxH3VLMResponseSchemaPresets`
- `UC_MiniMaxH3TimelineWindowSplitter`
- `UC_MiniMaxH3ANY2VAGuide`

**H3 VLM Schema Presets** (`UC_MiniMaxH3VLMResponseSchemaPresets`) and **H3 JSON to Prompt** (`UC_MiniMaxH3JSONToPrompt`) provide a dedicated structured-JSON MiniMax H3 prompt pipeline without altering existing VLM preset dropdowns or preset text. `UC_MiniMaxH3VLMResponseSchemaPresets` exposes all 19 standard and 19 motion (`[motion]`) MiniMax H3 presets paired with exact per-preset JSON response schemas (covering 3-field standalone, 5-field standalone, runtime 5-or-6-field `ANY2VA` with dual-role `<Picture 1>` and multi-picture turnaround, FL2VA 1-or-2 keyframe, specialized attribute-transfer, and multi-audio general/alt/mixed reference presets) using natural preset defaults (`-1` / `preset_default`), optional nested visual sentence-count bounds (`min_sentences_per_segment` / `max_sentences_per_segment`), optional detected video scene-cut locking (`detected_scene_cuts` / `scene_cut_tolerance`, directly connectable to `UC_H3RefVideoSegments.scene_cuts_list` or full-video `UC_H3RefVideoSegments.scene_cuts`), optional timeline segment-count bounds (`min_segments` / `max_segments`), an optional advanced `local_llm` toggle (off by default for full Gemini presets; turns on dedicated compact local-LLM presets), and top-and-bottom JSON framing for paired query presets. `UC_MiniMaxH3JSONToPrompt` validates declared Picture, Video, and multi-Audio limits, automatically fixes common subject-tag, possessive, and single-subject pronoun mistakes (`auto_correct_aliases`, enabled by default), joins nested visual sentence lists, snaps and corrects shot transitions against detected scene cuts within tolerance, rectifies timestamps, strips echoed channel/shot wrappers, places vocal delivery cues before `<d>` tags, compiles into the exact prompt sections and definition syntax (`:` vs `is`) for the active preset, and outputs the compiled prompt, reusable prompt builder state, and a preset-aware validation report. When multi-subject pronoun or subject-tag ambiguities remain, you can optionally wire `prompt`, `prompt_state`, and `validation_report` into `UC_MiniMaxH3PromptRepair` (**H3 Prompt Repair**) with a loaded Qwen text model to rewrite only the flagged lines (clean prompts pass straight through without loading the model).

**MOSS VLM Schema Presets** (`UC_MOSSVLMSchemaPresets`) and **Image Layout JSON to Format** (`UC_ImageLayoutJSONToFormat`) provide a dedicated structured-JSON MOSS-Image layout pipeline. `UC_MOSSVLMSchemaPresets` pairs all MOSS-Image layout and prose presets with compact JSON response schemas, dynamic text-to-image synthesis vs. image-edit grounding, optional multi-image role manifests with keep/discard tracking, coordinate-order controls, palette and visible-text toggles, item-count caps (defaulting to at most 8 items to keep local replies fast), Gemini-safe vs. strict local validation rules, and optional two-step box-first detection. `UC_ImageLayoutJSONToFormat` validates and cleans incoming layout JSON (automatically matching a connected reference image's width and height when left at 0, and optionally keeping first-step boxes locked) and outputs the formatted prompt, standardized JSON, bounding-box items compatible with `FLUX.3 Layout Prompt` and `UC_CreateBoundingBoxes`, and a validation report.

**Segmented Reference Video + Full-Video VLM Prompt Wiring** (`UC_H3RefVideoSegments` -> `UC_MiniMaxH3TimelineWindowSplitter` -> `UC_MiniMaxH3ClipContinuationSampler`, also shown as Mode 6 in `workflows/00_MMH3_LongPrompt_AllModes_Overview.json`):
1. Feed the source video into `UC_H3RefVideoSegments` to produce `frames_list`, `audio_list`, `lengths`, `tail_frames`, `scene_cuts`, unpadded per-segment `video_list`, and unpadded `vlm_frames_list` for image-frame captioning.
2. For a **single full-video Gemini pass**, connect `UC_H3RefVideoSegments.scene_cuts` (the scalar full-video output, not `scene_cuts_list`) to `detected_scene_cuts` on `UC_MiniMaxH3VLMResponseSchemaPresets`, pass the full source video + `system_instruction` + `response_schema` to Gemini, and compile the response with `UC_MiniMaxH3JSONToPrompt`. (When running per-segment VLM calls instead, pair `scene_cuts_list` with unpadded `video_list` for video-capable VLMs, or with `vlm_frames_list` for image-frame captioning like `UC_TextGenerate`.)
3. Connect the compiled full-video `prompt`, `UC_H3RefVideoSegments.lengths` (`segment_lengths`), `UC_H3RefVideoSegments.tail_frames` (`tail_frames`), and `UC_H3RefVideoSegments.trim_trailing_frames` (`trim_trailing_frames`) into `UC_MiniMaxH3TimelineWindowSplitter` (`mode = clip_continuation`), so overlap and trailing padding are explicit (and visible in `preview`) even if `lengths` passes through another node.
4. Connect `window_prompts`, `lengths`, `width`, `height`, and (when using video/audio reference) `frames_list` and `audio_list` to `UC_MiniMaxH3ClipContinuationEncoder` (leave `context_config` disconnected).
5. Route `positive` through your guider into `UC_MiniMaxH3ClipContinuationSampler` along with `latent` and `UC_H3RefVideoSegments.tail_frames` (set `audio_tail_frames = -1` if `audio_list` drives each segment externally, or `0` to match `tail_frames`), then decode `combined_latent`.

**Reusing finished clips:** `UC_MiniMaxH3ClipContinuationSampler` has `reuse_clips` on by default. A rerun loads finished clips up to the first one whose inputs changed, then samples that clip and every clip after it, because each clip starts from the end of the one before. An interrupted run also continues from its last finished clip. Keep the seed fixed, get the early clips right first, and edit from the last clip backward to save the most time. Changing the seed, model, LoRAs, steps, size, or text shared by every clip samples them all again. Clips are kept in ComfyUI's temp folder (up to 2 GB, oldest removed first) until ComfyUI restarts. If you replace a model or LoRA file under the same name, clips that use it are sampled every time until you restart ComfyUI.

- `UC_LegacyPromptPresets`
- `UC_LegacyPromptVideoPresets`
- `UC_UnifiedPresets`

### Loading, text generation, and text utilities

- `UC_LoadImage`
- `UC_LoadImagePath`
- `UC_LoadImageDirectory`
- `UC_LoadImageWithAlpha`
- `UC_SampleVideoFramesAsImages`
- `UC_MiniMaxH3RefVid`

**H3 Reference Video Components** prepares 24 fps reference frames, H3-ready audio, width, height, and frame count. Its final `video` output preserves the source resolution and framing, adjusting only timing and audio for nodes that accept VIDEO. `start_at_timestamp` skips the beginning of both video and audio: `0` skips nothing; positive seconds use H3 frame-count rounding. Duration is measured after that offset (`0` uses the remaining clip), with the usual H3 end padding. The live preview displays zero-based start frame, inclusive end frame, and output frame count; with automatic duration, end/count become available after video analysis. End frames can extend beyond the source because the final frame is repeated for padding. Only the separate `frames` output is matched to the nearest standard aspect ratio from Video Resolution Selector and center-cropped to its selected resolution. Audio is resampled to 32 kHz and padded only at the end to an 800-sample boundary, avoiding Core's H3 audio input-cropping issue; missing audio is filled with silence.
- `UC_ImagesToVideoTimeline`
- `UC_VideoTimelineText`
- `UC_LoraLoaderCLIPOnly`
- `UC_LoraLoaderModelOnly`: Applies a LoRA to the diffusion model with optional layer/block filters and an optional advanced `bypass` toggle (`False` by default) that applies LoRA weights dynamically during generation without modifying base model weights (useful when keeping base weights untouched or offloaded). Automatically detects specialized MiniMax H3 reference-row and step-interval output-head LoRAs.
- `UC_LoraStackLoaderModelOnly`: Applies multiple LoRAs to the diffusion model from a compact stack table, supports optional `"bypass": true` per stack entry to apply weights dynamically during generation without modifying base model weights, and automatically handles specialized MiniMax H3 reference-row and step-interval output-head LoRAs.
- `UC_LoraStack`
- `UC_LoadLaMaModel`
- `UC_TextGenerate`: Runs local text and vision-language models on images, videos, or Gemma 4 audio, with multi-image prompt labels, optional hard thinking-token cutoff (`max_thinking_tokens`), and automatic Gemma 4 vision token scaling for high-resolution images.
- `UC_TextGenerateQwen35SystemPrompt`
- `UC_MiniMaxH3PromptRepair`
- `UC_EmbeddingDetokenizerAnalysis`
- `UC_ImageToVideoPrompt`
- `UC_TagNormalizeCombine`
- `UC_FromList`
- `UC_CreateListOfSame`
- `UC_GetJsonValue`
- `UC_MiniMaxH3Cache`
- `UC_MiniMaxH3DiffusionCache`
- `UC_MiniMaxH3SlaAttentionConfig`
- `UC_MiniMaxH3ContextPatcher`
- `UC_MiniMaxH3SpatialTilePatcher`
- `UC_MiniMaxH3RefTokenPruner`
- `UC_MiniMaxH3KeyframeUntil`: Turns off MiniMax H3 `first_frame` / `last_frame` keyframe guidance once noise drops below `until` (`0.0` holds through the end; `1.0` turns keyframes off immediately from step 0 / `sigma=1.0`). Place after `UC_MiniMaxH3RadialAttentionConfig` and `UC_MiniMaxH3DiffusionCache` in the model chain.
- `UC_MiniMaxH3PDDAcc`
- `UC_MiniMaxH3LatentUpscaleLoader`
- `UC_MiniMaxH3LatentUpscale`
- `UC_UnifiedAttentionPatcher`
- `UC_ClipAttentionPatcher`: Sets the attention backend (`auto`, `sdpa`, `FlashAttention`, `SageAttention`, or `ComfyKitchen`) for long prompt and visual reads in `UC_TextGenerate`, keeping short decode steps on ComfyUI's normal path.
- `UC_VlmTokenPruner`: Prunes redundant image and video tokens before supported vision-language reads in `UC_TextGenerate` using statistical diversity, uniqueness, influence, or pixel-detail scoring, and can strip excessive Markdown formatting filler from text prompts (`helpers/vlm_token_prune_helpers.py`).
- `UC_Krea2NAG`
- `UC_Krea2EditPatcher`
- `UC_MOSSImageEditPatcher`
- `UC_MarkdownPreview`
- `UC_MermaidNote`
- `UC_MermaidPreview`
- `UC_BoldFrakturTextStyle`
- `UC_UnBoldFrakturTextStyle`
- `UC_WordJoiner`
- `UC_UnWordJoiner`
- `UC_JSONMinifyRepair`
- `UC_StringUnescape`
- `UC_TextConcatenateAutogrow`
- `UC_TextConcatenateListsAutogrow`
- `UC_Newline`
- `UC_LoadTextFilePath`
- `UC_LoadTextDirectory`
- `UC_MultilineTextToList`

### MiniMax H3 reference token pruning

Skip still, unchanged, or plain areas of Full Video references during MiniMax H3 generation to run faster and use less GPU memory while keeping moving subjects and detail.

1. Download the converted reference-pruning LoRA from [silveroxides/MiniMax-H3_tests (codecopsd)](https://huggingface.co/silveroxides/MiniMax-H3_tests/tree/main/codecopsd) and place it in `ComfyUI/models/loras` (or your configured external `loras` folder).
2. Load it as a LoRA on your MiniMax H3 model using `UC_LoraLoaderModelOnly` or `UC_LoraStackLoaderModelOnly` (both automatically detect MiniMax H3 reference-row LoRAs as well as step-interval output-head LoRAs).
3. Add `UC_MiniMaxH3RefTokenPruner` to the model chain. For Full Video references, turn on `ref_token_pruning` (`adaptive`, `fixed_rate`, or `threshold`) on `UC_MiniMaxH3MediaConfig`. For reference images, use the optional advanced `ref_image_pruning` setting (`off`, `prune_latent`, `prune_vlm`, or `prune_both`) directly on `UC_AdvancedMiniMaxH3ImageToVideo` or `UC_AdvancedMiniMaxH3RefMediaImageToVideo`.

### MiniMax H3 PDD Acc models

Download the PDD Acc file matching the MiniMax H3 diffusion model:

- [MiniMax H3 FL2VA PDD Acc 8-step](https://huggingface.co/aptech0081/MiniMax-H3-Acc-LoRAs-ComfyUI/blob/main/minimax_h3_fl2va_pdd_acc_8step_comfyui.safetensors)
- [MiniMax H3 Ref2VA PDD Acc 8-step](https://huggingface.co/aptech0081/MiniMax-H3-Acc-LoRAs-ComfyUI/blob/main/minimax_h3_ref2va_pdd_acc_8step_comfyui.safetensors)

Place the downloaded `.safetensors` file in `ComfyUI/models/loras`, or in the
configured external directory used by ComfyUI's `loras` model category. Restart
ComfyUI or refresh model files, then select it in `UC_MiniMaxH3PDDAcc`.

### MiniMax H3 4-step AnyFlow 2.0 LoRAs

Download the converted ComfyUI `.safetensors` files from [silveroxides/MiniMax-H3_tests (anyflow)](https://huggingface.co/silveroxides/MiniMax-H3_tests/tree/main/anyflow) and place them in `ComfyUI/models/loras` (or your configured external `loras` folder). Load the T2VA LoRA onto FL2VA or the Ref2VA LoRA onto Ref2VA at strength `1.0` with `UC_LoraLoaderModelOnly` or `UC_LoraStackLoaderModelOnly`. Sample 4 steps with `euler` at CFG `1.0` (using `BasicGuider`), standard `12.0` video and `3.0` audio shifts, and `UC_PiFlowScheduler` set to `pi-H3 v1.5 (4-step)` for T2VA or `custom` (`steps=4`, `min_raw_t=0.0`, `max_raw_t=1.0`, `final_step_size_scale=0.6`) for Ref2VA.

### MiniMax H3 latent upscaler and spatial tile patcher

`UC_MiniMaxH3LatentUpscaleLoader` and `UC_MiniMaxH3LatentUpscale` upscale MiniMax H3 video or joint audio-video latents directly in latent space without decoding and re-encoding through the heavy video VAE. Attached audio passes through unchanged. Download `.safetensors` checkpoints from [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler):

- [MiniMax H3 2D Latent Upscaler v1 (FP16, recommended)](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/blob/main/minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors)
- [MiniMax H3 2D Latent Upscaler v1 (BF16)](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/blob/main/minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors)
- [MiniMax H3 3D Latent Upscaler v1 (FP16)](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/blob/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors)
- [MiniMax H3 3D Latent Upscaler v1 (BF16)](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/blob/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors)

Place the `.safetensors` file in `ComfyUI/models/latent_upscale_models` (or in the configured external directory for `latent_upscale_models`), then select it in `UC_MiniMaxH3LatentUpscaleLoader`. Only `.safetensors` checkpoints are loaded through Unified Efficient Loader; legacy `.pth` files are rejected. The 2D v1 checkpoint is half the size of 3D v1, covers continuous `1.1x` to `4.0x` scales (`scale_by`, `dimensions`, or `megapixels` aligned to 32-pixel steps), and supports `sharpness` levels `1` (most faithful) through `6` (crispest). The 3D v1 checkpoint targets `2x`, `2.25x`, `2.5x`, and `4x` scales and ignores `sharpness`. Loaded models also work with Core's **MiniMax H3 Latent Upscale With Model**, and Core-loaded 3D models work with `UC_MiniMaxH3LatentUpscale`.

For second-pass refinement of upscaled high-resolution clips that exceed single-pass GPU memory, patch the MiniMax H3 model with `UC_MiniMaxH3SpatialTilePatcher` (stackable directly onto `UC_MiniMaxH3ContextPatcher`, `UC_UnifiedAttentionPatcher`, and `UC_MiniMaxH3Cache`) and feed it through `BasicGuider` or `CFGGuider` into standard `SamplerCustomAdvanced` or `UC_MiniMaxH3ClipContinuationSampler`. Evaluating and blending overlapping 2D spatial tiles at every denoising step avoids tile seams, color drift, and custom sampler loops while preserving full reference media and cropping keyframe guides per tile.

Reference wiring (paste directly into ComfyUI `MarkdownNote` / `Note`, or select `minimax_h3_latent_upscale` on `UC_HighResolutionTilingGuide` -> `UC_MarkdownPreview`):

```text
[Base H3 Latent] ──► UC_MiniMaxH3LatentUpscale ◄── UC_MiniMaxH3LatentUpscaleLoader (2d_conv_v1 / 3d_conv_v1)
                               │ (upscaled video latent; attached audio unchanged)
[MiniMax H3 Model] ─► UC_MiniMaxH3ContextPatcher ─► UC_MiniMaxH3SpatialTilePatcher ─► UC_UnifiedAttentionPatcher ─► UC_MiniMaxH3Cache
                               │
[BasicScheduler + SplitSigmasDenoise (denoise 0.35–0.50)] + [BasicGuider / CFGGuider] + [Upscaled Latent]
                               ▼
     SamplerCustomAdvanced (or UC_MiniMaxH3ClipContinuationSampler) ──► MiniMaxH3VAEDecode
```

### Unified Attention Patcher

`UC_UnifiedAttentionPatcher` returns a cloned model with one selected attention
backend. Connect its `model` output in place of the original model. The
`disabled` mode returns the input model unchanged.

| Attention mode | Applies to | Optional runtime requirement | Behavior |
| --- | --- | --- | --- |
| `ComfyKitchen` | General model attention | ComfyUI Core `comfy_kitchen` (NVIDIA or AMD GPU) | Uses ComfyUI Core's built-in quantized INT8 attention (`comfy_kitchen_int8`), falling back to PyTorch attention when unavailable. |
| `FlashAttention` | Attention calls without a mask | A compatible package providing `flash_attn` or `flash_attn_interface` | Uses FlashAttention. `allow_compile` permits compilation after the initial run. |
| `SageAttention` | General model attention | `sageattention`; `sageattn3` or `sageattn3_per_block_mean` additionally need `sageattn3` | Select a Sage kernel from `sage_mode`. `allow_compile` permits compilation after the initial run. |
| `Sparse / Spark-Attn` | General self-attention (and MiniMax H3 low-VRAM chunked path) | Updated `comfy-kitchen` with Spark-Attn (`PR 367+` CUDA / `PR 368+` AMD ROCm; `PR 392+` for head dims 64/96/256) | Training-free sparse attention that keeps a chosen percentage of detail exact and summarizes the rest. Works without requiring ComfyUI Core PR 17988. |
| `Sparse / MiniMax H3 SLA` | MiniMax H3 self-attention only | CUDA and Triton | Routes each H3 attention block to selected key blocks while retaining dense attention where sparse routing is unsuitable. |
| `Sparse / MiniMax H3 Sol` | MiniMax H3 self-attention only | CUDA and Triton | Speeds up MiniMax H3 generation in full precision without low-bit quantization, summarizing skipped regions instead of dropping them. |

`Sparse / Spark-Attn` speeds up long video or image runs on supported CUDA or AMD ROCm GPUs without
requiring special LoRAs or weights. Keep `keep_percent` around `20.0` as a
balanced default (higher = closer to full quality, lower = faster). Raise
`start_percent` or lower `end_percent` to keep early composition or final
finishing steps at full quality; active step ranges are resolved automatically
from the sampler's active sigma schedule at runtime. On MiniMax H3 reference-video
or multi-reference runs, switch `sink_conditioning` from `exact_kv_and_rows` to
`text_and_audio` to keep prompt and audio at full quality while letting large
reference visuals benefit from sparse speedup. If your installed
`comfy-kitchen` wheel does not include Spark-Attn yet, the node stops with a
clear update message instead of failing with an internal error.

SLA uses its selected `dense_backend` for deliberate dense steps and sparse
fallbacks. `auto` retains the incoming ComfyUI-selected attention callable. No
attention package, model checkpoint, or LoRA is downloaded by this node.

`Sparse / MiniMax H3 Sol` speeds up MiniMax H3 generation in full BF16/FP16
precision via Triton without INT8 quality loss. Keep `start_percent=0.0` and
`end_percent=1.0` for 2-step or 4-step pi-H3 adapters, or raise `start_percent`
on longer runs to keep early scene layout at full quality.
`sink_conditioning="exact_kv_and_rows"` keeps prompt, reference media, and
generated audio at full quality, while `text_and_audio` protects prompt and
audio only so large reference videos run faster.

#### SageAttention MiniMax H3 memory option

`h3_memory_optimizations` is available only inside the `SageAttention` mode. It
requires a CUDA MiniMax H3 model and a compatible SageAttention installation.
It reduces the H3 attention path's peak memory use; selecting it for another
model raises an error rather than silently applying a different patch.

#### MiniMax H3 SLA controls

SLA is experimental and only patches MiniMax H3 models with 128-dimensional
attention heads. It does not modify ComfyUI Core files or model weights. The
`minimax_h3_sla_config` input on `UC_UnifiedAttentionPatcher` is optional.
Connect `UC_MiniMaxH3SlaAttentionConfig` to configure its documented controls;
omitting it uses their defaults.

- Main SLA controls:
  - `sparsity`: fraction of ordinary key blocks skipped. Start with the
  default `0.90`; compare output and speed against dense attention for each
  model, resolution, duration, and sampler.
  - `block_size`: routing granularity. Smaller blocks retain finer temporal
  and audio detail at additional routing cost.
  - `dense_tail_steps`: final sampler steps retained on dense attention for
  detail recovery. Set `0` to allow sparse routing at every eligible step.
  - `protect_reference_media`: `Off` adds no visual-reference quota; `Light`
  retains the best-scoring 15% of each reference block range; `Heavy
  Enforcement` retains every reference block.
  - `dense_backend`: `comfy_kitchen`, `auto`, `pytorch`, or a value from
  `CUSTOM_SAGE_MODES`. A selected unavailable backend raises an actionable
  error before sampling.
- `UC_MiniMaxH3SlaAttentionConfig` controls:
  - `minimum_sequence_length`: sequences below this threshold stay on the
  selected dense attention path.
  - `dense_steps`: comma-separated zero-based steps or inclusive ranges kept
  dense, such as `0,3-5`. Default `0` preserves the first sampling step.
  - `protect_audio`: preserves text and audio ranges in every sparse key
  selection.
  - `disable_fp16_accumulation`: disables FP16/BF16 reduced-precision matmul
  accumulation for this SLA sampling run, then restores prior settings.
  - `stabilize_routing`: biases near-cutoff block selection toward the prior
  sampling step. Use it only when motion detail is unstable; it retains a
  bounded routing history while sampling.

SLA calls stay dense when the call is masked, not MiniMax H3 packed
self-attention, uses an unsupported dtype/device, falls below the minimum
sequence length, falls in `dense_steps` or the configured dense tail, lacks
MiniMax H3 layout metadata, or when the sparse kernel fails. Each reason is
reported once in the ComfyUI console for that sampling run. A sparse-kernel
failure also disables further sparse attempts for the remainder of that run.
This preserves a usable model path when SLA cannot apply, but it also means a
run may receive less acceleration than its selected sparsity suggests.

### Krea2 Normalized Attention Guidance

`UC_Krea2NAG` enables negative prompts on Krea2 models even when sampling at
`CFG 1.0`, steering attention away from unwanted concepts without the quality
breakdown caused by standard CFG on distilled or few-step runs. Unlike ComfyUI
Core's built-in `Normalized Attention Guidance` node (which is bypassed on
Krea2 whenever the positive and negative prompts have different token lengths),
`UC_Krea2NAG` processes positive and negative prompts at their native lengths
and skips the redundant second model pass when `CFG` is `1.0`.

Connect the Krea2 `model` through `UC_Krea2NAG` to your sampler. By default it
uses the negative conditioning connected to your sampler; connect `nag_negative`
only when you want a separate negative prompt specifically for NAG or are using
a guider without a negative input.

- `nag_scale`: how strongly to push away from the negative prompt (default
  `5.0`). Higher values remove unwanted elements more aggressively; `1.0` or
  lower turns guidance off.
- `nag_tau`: safety limit that prevents strong guidance from causing color burn
  or visual artifacts (default `2.5`). Lower values keep the image closer to
  normal output; higher values allow stronger changes.
- `nag_alpha`: how much of the guided result is blended into the original image
  features (default `0.25`). Raising it strengthens the negative prompt effect;
  `0.0` turns guidance off.
- `start_percent` and `end_percent`: sampling range where guidance is active
  (defaults `0.0` to `1.0`). Lowering `end_percent` (for example to `0.5`) stops
  guidance halfway through sampling to save generation time while keeping most
  of the negative prompt effect.

### Krea2 Edit Patcher

`UC_Krea2EditPatcher` configures a Krea2 diffusion model for reference-guided image editing, character transfer, and two-image scene composition using clean `ModelPatcher` object patches while keeping ComfyUI's native `comfy-kitchen` RoPE kernels and fast attention backends active.

Connect your Krea2 `model` (after any edit LoRA loader) through `UC_Krea2EditPatcher` to your sampler. You can supply references either as pre-encoded `reference_latent` / `reference_latent_b` inputs or by connecting `source_image` / `source_image_b` together with `vae` so the node fits and VAE-encodes them cleanly before sampling begins (preventing mid-sampling VRAM eviction).

- `ref_boost` and `ref_boost_a`: reference attention fidelity dials for the primary/subject reference and the scene reference in two-image workflows (default `1.0`; raising toward `4.0` strengthens identity and appearance preservation).
- `boost_mode`: selects `Fast / Key Scaling (FlashAttention)` (scales reference keys directly without allocating a dense attention mask, keeping FlashAttention and SageAttention active) or `Exact / Logit Bias` (reproduces the exact training logit bias with a session-cached mask).
- `ref_position` and `ref_position_a`: RoPE position placement (`aligned (trained)` pins the reference to the output canvas layout, `beside (right of target)` shifts it next to the canvas for flexible restaging, and `bag of features` collapses spatial coordinates).
- `fit_mode`, `target_width`, and `target_height`: control how connected source images are fitted to the target generation aspect ratio in pixel space before VAE encoding.
- `cache_text_fusion`: caches the timestep-invariant TextFusion transformer output on step 0 so it is reused across all remaining sampling steps (default `True`).

### MOSS-Image Edit Patcher

`UC_MOSSImageEditPatcher` configures a MOSS-Image diffusion model for reference-guided image editing, character or style transfer, and masked inpainting using clean reference attention across all 42 transformer blocks and spatial structure retention on the Flux 2 latent grid.

Connect the MOSS-Image `model` (after `ModelSamplingAuraFlow` with `shift = 5.0`) through `UC_MOSSImageEditPatcher` to your sampler. You can supply the reference image in any of three ways: connect a `Flux 2` `VAEEncode` latent to `reference_latent` on the patcher, attach reference images to your positive conditioning with `ReferenceLatent` or `UC_AdvancedVisualConditioningEncode` (with `vae` connected, optional `image_strength` reference emphasis, and `moss_edit_format` matching ComfyUI Core's `ai-toolkit`, `ai-toolkit (kv_cache off)`, or `Moss-Image-Edit` LoRA layouts), or pass the `VAEEncode` latent directly into your sampler's `latent_image` input at `denoise = 1.0`.

- `preset`: selects the editing profile (`balanced_edit`, `preserve_structure`, `subject_reference`, `style_reference`, or `inpaint_only`).
- `strength`: controls how strongly the 42 transformer blocks pull visual details and appearance from the reference image (default `0.65`; `0.0` disables reference attention).
- `structure_retention`: controls how strongly the reference image's spatial layout, pose, and unedited background are preserved during the early composition steps (default `0.50`; set to `0.0` when placing a reference subject into a new pose or scene).
- `uncond_skip_layer_22`: bypasses transformer block 22 on the negative prompt pass, matching OpenMOSS's recommended two-pass guidance setting without adding a third sampling pass (default `True`).
- `reference_latent` and `mask` (optional): direct `LATENT` and `MASK` inputs for source-image editing and region-locked inpainting.

### Scheduler presets

- `Ideogram4SchedulerPreset`
- `UC_H3LoopSampler`
- `UC_SamplerDMADReNoise`
- `UC_DMADSchedule`
- `UC_PiFlowScheduler`
- `UC_SigmaRescale`
- `UC_DiscardPenultimateSigma`
- `UC_SigmasPreview`
- `UC_SigmoidOffsetScheduler`
- `UC_PowerShiftScheduler`
- `UC_RadianceShiftScheduler`
- `UC_SigmaCurveFromPointsScheduler`
- `UC_SigmaCurvePchipScheduler`

The migrated schedulers also register `sigmoid_offset`, `power_shift`,
`radiance_shift`, `sigma_curve_from_points`, and `sigma_curve_pchip` for Core
scheduler selectors. The Power Shift scheduler was inspired by
[InverserSquaredScheduler](https://github.com/Clybius/ComfyUI-ClybsChromaNodes/blob/main/clyb_Schedulers.py).

`UC_SigmaRescale` maps an existing schedule to exact start and end sigma
values without changing its shape or number of steps.

`UC_PiFlowScheduler` builds a shifted few-step schedule with an independently
scaled final step using the connected model's flow shift. Pick a `preset`
(`pi-H3 v1.5 (4-step)`, `pi-H3 v1.5 (2-step)`, `pi-H3 v1 (4-step)`, or
`pi-H3 v1 (2-step)`) to apply the matching schedule with a single dropdown, or
select `custom` to expose manual `steps`, `min_raw_t`, `max_raw_t`, and
`final_step_size_scale` controls. Connect after `MiniMaxH3SigmaShift` when
overriding the default flow shift.

The dedicated scheduler nodes do not include Core-style denoise controls or
optional penultimate-sigma controls. Connect `UC_SigmaRescale` after a
scheduler when setting image-to-image noise levels. Connect
`UC_DiscardPenultimateSigma` when the selected sampler requires penultimate
sigma removal. Radiance Shift performs its required compensated removal
internally. Sigmoid Offset retains its model-specific `start_sigma`
adjustment.

### Unified Noise

`UC_UnifiedNoise` generates starting noise for `SamplerCustomAdvanced` across
image, video, and joint audio-video models (`NestedTensor` latents such as
MiniMax H3 and LTX-2), supporting standard Gaussian, fractal, pyramid, Perlin,
wavelet, Brownian, Laplacian, and Student-t noise patterns along with optional
temporal frame coherence for video latents.

### Logic and math

- `UC_LogicIF`
- `UC_LogicAND`
- `UC_LogicOR`
- `UC_LogicNOT`
- `UC_LogicXOR`
- `UC_MathAdd`
- `UC_MathAddList`
- `UC_MathSubtract`
- `UC_MathSubtractList`
- `UC_MathMultiply`
- `UC_MathMultiplyList`
- `UC_MathDivide`
- `UC_MathDivideList`
- `UC_MathPower`
- `UC_MathFloor`
- `UC_MathCeil`
- `UC_MathRound`
- `UC_MathModulo`
- `UC_MathAbs`
- `UC_MathSqrt`
- `UC_MathSin`
- `UC_MathCos`
- `UC_MathTan`
- `UC_MathMin`
- `UC_MathMinList`
- `UC_MathMax`
- `UC_MathMaxList`
- `UC_MathClamp`
- `UC_MathNumberConvert`
- `UC_StringToNumber`
- `UC_NumberToString`
- `UC_MathCompare`
- `UC_MathOperation`
- `UC_MathAspectRatio`

These nodes replace the equivalent nodes from ComfyUI-LogicMath, ComfyUI_SigmoidOffsetScheduler,
and ComfyUI_PowerShiftScheduler. Remove the standalone pack before accepting ComfyUI's workflow
replacement prompt.
