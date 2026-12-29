# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from types import SimpleNamespace

import torch

from tokenspeed.runtime.multimodal.inputs import (
    Modality,
    MultimodalDataItem,
    is_mm_pad_value,
    is_mm_pad_value_for,
    resolve_mm_pad_substitute_ids,
    substitute_mm_pad_,
)


def _item(modality: Modality, content_hash: int) -> MultimodalDataItem:
    item = MultimodalDataItem(modality=modality, hash=content_hash)
    item.set_pad_value()
    return item


def test_content_pad_ids_preserve_modality_inside_int32_range():
    items = [_item(modality, -1) for modality in Modality]
    values = torch.tensor([item.pad_value for item in items], dtype=torch.int64)

    assert len(set(values.tolist())) == len(Modality)
    assert bool(is_mm_pad_value(values).all())
    assert int(values.max()) < 2**31
    # The execution buffer uses int32, including the top of the audio range.
    assert torch.tensor(values.tolist(), dtype=torch.int32).tolist() == values.tolist()
    for index, modality in enumerate(Modality):
        expected = [False] * len(Modality)
        expected[index] = True
        assert is_mm_pad_value_for(values, modality).tolist() == expected


def test_substitution_restores_each_modality_token_in_place():
    image = _item(Modality.IMAGE, 1)
    audio = _item(Modality.AUDIO, 2)
    input_ids = torch.tensor(
        [7, image.pad_value, audio.pad_value, 8], dtype=torch.int32
    )

    output = substitute_mm_pad_(
        input_ids,
        {Modality.IMAGE: 200005, Modality.AUDIO: 200023},
    )

    assert output is input_ids
    assert input_ids.tolist() == [7, 200005, 200023, 8]


def test_resolve_mtp_tokens_supports_specific_and_shared_model_configs():
    inkling = SimpleNamespace(
        image_placeholder_token_id=200005,
        audio_placeholder_token_id=200023,
    )
    assert resolve_mm_pad_substitute_ids(inkling) == {
        Modality.IMAGE: 200005,
        Modality.AUDIO: 200023,
    }

    shared = SimpleNamespace(media_placeholder_token_id=163605)
    assert resolve_mm_pad_substitute_ids(shared) == {
        modality: 163605 for modality in Modality
    }

    explicit_zero = SimpleNamespace(image_token_id=0, media_placeholder_token_id=9)
    assert resolve_mm_pad_substitute_ids(explicit_zero)[Modality.IMAGE] == 0

    glm53_flash = SimpleNamespace(
        model_type="glm53_flash",
        image_token_id=154_854,
        video_token_id=154_855,
    )
    assert resolve_mm_pad_substitute_ids(glm53_flash) == {
        Modality.IMAGE: 154_854,
        Modality.VIDEO: 154_854,
    }

    nested_explicit_beats_outer_transport_placeholder = SimpleNamespace(
        image_placeholder_token_id=9,
        text_config=SimpleNamespace(image_token_id=10),
    )
    assert (
        resolve_mm_pad_substitute_ids(
            nested_explicit_beats_outer_transport_placeholder
        )[Modality.IMAGE]
        == 10
    )
