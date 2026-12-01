from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest

from flockform.storage.database import ExtractionStore, StoredMask


def test_save_batches_masks_and_reuses_verified_photo_id():
    store = ExtractionStore.__new__(ExtractionStore)
    store.conn = Mock()
    store.conn.transaction.side_effect = nullcontext
    store.ensure_photo = Mock()
    masks = [StoredMask(i, [0, 0, 10, 10], b'clean', b'norm', b'skel', 2., None, None) for i in range(3)]
    store.save(sha256(b'source').hexdigest(), 'v', Path('source.jpg'), b'source', {}, masks, photo_id=42)
    store.ensure_photo.assert_not_called()
    inserts = [call for call in store.conn.execute.call_args_list if 'INSERT INTO graffiti_tags' in call.args[0]]
    assert len(inserts) == 1
    assert inserts[0].args[0].count('%s') == len(inserts[0].args[1]) == 30
    assert 'content_sha256 = %s FOR UPDATE' in store.conn.execute.call_args_list[0].args[0]


def test_supplied_photo_id_must_match_hash_before_replacement():
    store = ExtractionStore.__new__(ExtractionStore)
    store.conn = Mock()
    store.conn.transaction.side_effect = nullcontext
    store.conn.execute.return_value.fetchone.return_value = None
    with pytest.raises(ValueError, match='Photo ID'):
        store.save(sha256(b'source').hexdigest(), 'v', Path('source.jpg'), b'source', {}, [], photo_id=42)
    assert store.conn.execute.call_count == 1
