"""Resolve the Whisper deployment and check its worker on native AMD64 without model weights."""

from tempfile import TemporaryDirectory

from transformers import WhisperConfig
from vllm.v1.worker.gpu.model_states.encoder_decoder import EncoderDecoderModelState
from vllm_omni.config.resolver import resolve_omni_config
from vllm_omni.engine.omni_engine_base import _derive_supported_tasks
from vllm_omni.worker_v2.model_states.whisper import OmniWhisperModelState

with TemporaryDirectory() as model:
    WhisperConfig(architectures=["WhisperForConditionalGeneration"]).save_pretrained(model)
    config = resolve_omni_config(
        model,
        trust_remote_code=False,
        deploy_config_path=None,
        cli_overrides={"dtype": "float16"},
        stage_overrides=None,
        strategy_config_path=None,
    )
    (stage,) = config.stage_configs
    assert _derive_supported_tasks([stage]) == ("transcription",)
    assert stage.scheduler_config.max_num_seqs == 1
    assert OmniWhisperModelState.prepare_inputs_embeds is EncoderDecoderModelState.prepare_inputs_embeds
