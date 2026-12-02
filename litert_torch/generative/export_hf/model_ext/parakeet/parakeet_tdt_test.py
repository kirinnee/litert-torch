# Copyright 2026 The LiteRT Torch Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for `ParakeetTDT`."""

import os
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from litert_torch.generative.export_hf.model_ext.parakeet import parakeet_tdt
import torch

# Sizes read from the NeMo configs of the two public Parakeet TDT checkpoints.
_PARAKEET_0_6B = dict(
    blank_idx=8192,
    vocab_size=8192,
    pred_rnn_layers=2,
    pred_hidden=640,
    nfilt=128,
    encoder_hidden=1024,
)
_PARAKEET_110M = dict(
    blank_idx=1024,
    vocab_size=1024,
    pred_rnn_layers=1,
    pred_hidden=640,
    nfilt=80,
    encoder_hidden=512,
)
_NUM_FRAMES = 63


def _fake_nemo_model(
    *,
    blank_idx,
    vocab_size,
    pred_rnn_layers,
    pred_hidden,
    nfilt,
    encoder_hidden
):
  """Returns an object exposing the NeMo attributes ParakeetTDT reads."""
  return types.SimpleNamespace(
      decoder=types.SimpleNamespace(
          blank_idx=blank_idx,
          vocab_size=vocab_size,
          pred_rnn_layers=pred_rnn_layers,
          pred_hidden=pred_hidden,
      ),
      preprocessor=types.SimpleNamespace(
          featurizer=types.SimpleNamespace(nfilt=nfilt)
      ),
      joint=types.SimpleNamespace(encoder_hidden=encoder_hidden),
  )


def _parakeet_from_dims(**dims) -> parakeet_tdt.ParakeetTDT:
  """Builds a ParakeetTDT without loading NeMo, from NeMo-style sizes."""
  wrapper = parakeet_tdt.ParakeetTDT.__new__(parakeet_tdt.ParakeetTDT)
  wrapper._dims = parakeet_tdt._ModelDims.from_nemo_model(
      _fake_nemo_model(**dims)
  )
  return wrapper


class _FakeConformerEncoder(torch.nn.Module):
  """Stands in for the NeMo encoder: returns [B, features, T] zeros."""

  def __init__(self, features: int):
    super().__init__()
    self._features = features

  def forward(self, audio_signal, length=None):
    del length
    return torch.ones(1, self._features, _NUM_FRAMES), None


class _FakeRnntDecoder(torch.nn.Module):

  def __init__(self, hidden: int):
    super().__init__()
    self._hidden = hidden

  def predict(self, input_ids, states, add_sos=False):
    del add_sos
    return torch.zeros(1, self._hidden, input_ids.shape[1]), states


class _FakeRnntJoint(torch.nn.Module):
  """Records the encoder input it sees and returns [B, T, U, 1]-shaped logits."""

  def __init__(self, encoder_hidden: int):
    super().__init__()
    self.encoder_hidden = encoder_hidden
    self.joint_net = torch.nn.Identity()
    self.seen_encoder_shape = None

  def set_fuse_loss_wer(self, value):
    del value

  def forward(self, encoder_outputs, decoder_outputs):
    self.seen_encoder_shape = tuple(encoder_outputs.shape)
    return torch.zeros(1, encoder_outputs.shape[2], decoder_outputs.shape[1], 1)


class ModelDimsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("parakeet_0_6b", _PARAKEET_0_6B),
      ("parakeet_110m", _PARAKEET_110M),
  )
  def test_reads_sizes_from_nemo_model(self, dims):
    result = parakeet_tdt._ModelDims.from_nemo_model(_fake_nemo_model(**dims))

    self.assertEqual(
        result,
        parakeet_tdt._ModelDims(
            blank_token_id=dims["blank_idx"],
            vocab_size=dims["vocab_size"],
            num_layers=dims["pred_rnn_layers"],
            hidden_dim=dims["pred_hidden"],
            num_mels=dims["nfilt"],
        ),
    )


class ParakeetTDTFromConfigTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("parakeet_0_6b", _PARAKEET_0_6B),
      ("parakeet_110m", _PARAKEET_110M),
  )
  def test_decode_start_token_is_the_blank_id(self, dims):
    wrapper = _parakeet_from_dims(**dims)

    self.assertEqual(wrapper.get_decode_start_token_id(), dims["blank_idx"])

  @parameterized.named_parameters(
      ("parakeet_0_6b", _PARAKEET_0_6B),
      ("parakeet_110m", _PARAKEET_110M),
  )
  def test_decoder_sample_input_uses_lstm_layers_and_hidden(self, dims):
    wrapper = _parakeet_from_dims(**dims)
    encoder_output = (torch.zeros(1, dims["encoder_hidden"], _NUM_FRAMES),)

    _, tokens, hidden, cell = wrapper.get_decoder_sample_input(
        encoder_output, num_tokens=4
    )

    self.assertEqual(tuple(tokens.shape), (1, 4))
    expected = (dims["pred_rnn_layers"], 1, dims["pred_hidden"])
    self.assertEqual(tuple(hidden.shape), expected)
    self.assertEqual(tuple(cell.shape), expected)

  @parameterized.named_parameters(
      ("parakeet_0_6b", _PARAKEET_0_6B),
      ("parakeet_110m", _PARAKEET_110M),
  )
  def test_metadata_carries_blank_id_and_mel_bins(self, dims):
    wrapper = _parakeet_from_dims(**dims)

    metadata = wrapper.get_speech2text_metadata(export_config=None)

    self.assertEqual(list(metadata.decode_start_token_ids), [dims["blank_idx"]])
    self.assertEqual(metadata.log_mel_spectrogram_config.n_mels, dims["nfilt"])

  def test_metadata_without_a_loaded_model_leaves_runtime_defaults(self):
    metadata = parakeet_tdt.ParakeetTDT.get_speech2text_metadata(
        parakeet_tdt.ParakeetTDT, export_config=None
    )

    self.assertTrue(metadata.asr_model_type.HasField("parakeet"))
    self.assertEmpty(metadata.decode_start_token_ids)
    self.assertFalse(metadata.log_mel_spectrogram_config.HasField("n_mels"))

  @parameterized.named_parameters(
      ("parakeet_0_6b", _PARAKEET_0_6B),
      ("parakeet_110m", _PARAKEET_110M),
  )
  def test_reference_logits_span_the_model_vocab(self, dims):
    wrapper = _parakeet_from_dims(**dims)
    wrapper._model = mock.MagicMock()
    wrapper._model.transcribe.return_value = [
        types.SimpleNamespace(y_sequence=torch.tensor([3, 4, 5]))
    ]

    output = wrapper.run_original_model({"audio": mock.MagicMock()})

    self.assertEqual(output.logits.shape[-1], dims["vocab_size"])


class EncoderWidthTest(parameterized.TestCase):

  def test_narrow_encoder_output_is_zero_padded_to_runtime_width(self):
    model = types.SimpleNamespace(encoder=_FakeConformerEncoder(512))
    encoder = parakeet_tdt.ParakeetTDTEncoder(model)

    (hidden_states,) = encoder(torch.zeros(1, 80, 500))

    self.assertEqual(tuple(hidden_states.shape), (1, 1024, _NUM_FRAMES))
    self.assertTrue(torch.all(hidden_states[:, :512] == 1))
    self.assertTrue(torch.all(hidden_states[:, 512:] == 0))

  def test_full_width_encoder_output_is_unchanged(self):
    model = types.SimpleNamespace(encoder=_FakeConformerEncoder(1024))
    encoder = parakeet_tdt.ParakeetTDTEncoder(model)

    (hidden_states,) = encoder(torch.zeros(1, 128, 500))

    self.assertEqual(tuple(hidden_states.shape), (1, 1024, _NUM_FRAMES))
    self.assertTrue(torch.all(hidden_states == 1))

  @parameterized.named_parameters(
      ("parakeet_0_6b", 1024),
      ("parakeet_110m", 512),
  )
  def test_decoder_joint_sees_the_real_encoder_width(self, encoder_hidden):
    joint = _FakeRnntJoint(encoder_hidden)
    model = types.SimpleNamespace(
        decoder=_FakeRnntDecoder(hidden=640), joint=joint
    )
    decoder = parakeet_tdt.ParakeetTDTDecoder(model)
    padded = torch.zeros(1, 1024, _NUM_FRAMES)
    state = torch.zeros(1, 1, 640)

    decoder(padded, torch.zeros(1, 4, dtype=torch.int32), state, state.clone())

    self.assertEqual(joint.seen_encoder_shape, (1, encoder_hidden, _NUM_FRAMES))


class LoadNemoModelTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.nemo_asr = mock.MagicMock()
    self.asr_model_cls = self.nemo_asr.models.asr_model.ASRModel
    self.tmp_dir = self.create_tempdir().full_path

  def _touch(self, name: str) -> str:
    path = os.path.join(self.tmp_dir, name)
    with open(path, "wb"):
      pass
    return path

  def test_local_nemo_file_uses_restore_from(self):
    path = self._touch("model.nemo")

    result = parakeet_tdt.ParakeetTDT._load_nemo_model(self.nemo_asr, path)

    self.asr_model_cls.restore_from.assert_called_once_with(path)
    self.asr_model_cls.from_pretrained.assert_not_called()
    self.assertIs(result, self.asr_model_cls.restore_from.return_value)

  def test_local_dir_with_single_nemo_file_uses_restore_from(self):
    path = self._touch("parakeet-tdt-0.6b-v3.nemo")
    self._touch("config.json")

    result = parakeet_tdt.ParakeetTDT._load_nemo_model(
        self.nemo_asr, self.tmp_dir
    )

    self.asr_model_cls.restore_from.assert_called_once_with(path)
    self.asr_model_cls.from_pretrained.assert_not_called()
    self.assertIs(result, self.asr_model_cls.restore_from.return_value)

  def test_local_dir_without_nemo_file_raises(self):
    self._touch("config.json")

    with self.assertRaisesRegex(FileNotFoundError, "No .nemo file found"):
      parakeet_tdt.ParakeetTDT._load_nemo_model(self.nemo_asr, self.tmp_dir)

    self.asr_model_cls.restore_from.assert_not_called()
    self.asr_model_cls.from_pretrained.assert_not_called()

  def test_local_dir_with_multiple_nemo_files_raises(self):
    self._touch("a.nemo")
    self._touch("b.nemo")

    with self.assertRaisesRegex(ValueError, "Multiple .nemo files found"):
      parakeet_tdt.ParakeetTDT._load_nemo_model(self.nemo_asr, self.tmp_dir)

    self.asr_model_cls.restore_from.assert_not_called()
    self.asr_model_cls.from_pretrained.assert_not_called()

  def test_hub_model_id_uses_from_pretrained(self):
    model_id = "nvidia/parakeet-tdt-0.6b-v3"

    result = parakeet_tdt.ParakeetTDT._load_nemo_model(self.nemo_asr, model_id)

    self.asr_model_cls.from_pretrained.assert_called_once_with(model_id)
    self.asr_model_cls.restore_from.assert_not_called()
    self.assertIs(result, self.asr_model_cls.from_pretrained.return_value)


if __name__ == "__main__":
  absltest.main()
