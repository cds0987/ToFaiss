from unittest.mock import patch

import pytest

from libs.load import load_faiss_index


def test_does_not_mix_local_index_with_hf_metadata():
    with patch("libs.load._load_local_artifacts", side_effect=FileNotFoundError), patch(
        "libs.load._load_hf_artifacts",
        side_effect=RuntimeError("hf missing"),
    ):
        with pytest.raises(FileNotFoundError, match="matching metadata"):
            load_faiss_index(
                directoryidx="local-or-hf",
                fileidx="sample",
                directorymeta="local-or-hf",
                filemeta="sample",
            )
