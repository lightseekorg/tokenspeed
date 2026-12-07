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

"""Shared model mounts may contain unrelated inaccessible symlink targets."""

from pathlib import Path

from minimax_amd_preflight import cache_entry_names, model_inventory


def test_unrelated_symlink_is_not_followed(tmp_path: Path):
    # A loop makes target metadata unavailable even when tests run as root.
    # Mount discovery must still list the name and find the usable model.
    (tmp_path / "other-model").symlink_to("other-model")
    snapshot = tmp_path / "MiniMax-M3.1-Flash"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    assert cache_entry_names(tmp_path) == ["MiniMax-M3.1-Flash", "other-model"]
    found = model_inventory(tmp_path)
    assert [item["path"] for item in found] == [str(snapshot)]
    assert found[0]["config_present"] is True


def test_inventory_only_reads_selected_model(tmp_path: Path):
    selected = (
        tmp_path / "models--MiniMaxAI--MiniMax-M3.1-Flash" / "snapshots" / "revision"
    )
    selected.mkdir(parents=True)
    (selected / "config.json").symlink_to("../../blobs/missing-config")
    unrelated = tmp_path / "models--MiniMaxAI--OtherModel" / "snapshots" / "revision"
    unrelated.mkdir(parents=True)
    (unrelated / "config.json").write_text("not valid JSON")
    found = model_inventory(tmp_path)
    assert len(found) == 1
    assert found[0]["path"] == str(selected)
    assert found[0]["config_present"] is False
    assert found[0]["config_symlink"] is True
    assert found[0]["config_link_target"] == "../../blobs/missing-config"
