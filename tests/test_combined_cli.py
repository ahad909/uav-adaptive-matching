import json

import cv2
import numpy as np
import pytest

from main import main


def test_rejects_textureless_image_with_null_matrix(tmp_path, capsys):
    filename = str(tmp_path/'empty.png')
    assert cv2.imwrite(filename,np.zeros((90,100),np.uint8))
    assert main([filename,filename]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data['sensed_to_reference'] is None and data['stop'] == 'rejected'
    assert data['attempt_count'] == len(data['attempts']) == 5


def test_missing_image_is_an_input_error(tmp_path):
    filename = str(tmp_path/'missing.png')
    with pytest.raises(SystemExit) as exit_info:
        main([filename,filename])
    assert exit_info.value.code == 2


def test_cli_matrix_maps_first_image_to_second(tmp_path,capsys):
    rng = np.random.default_rng(867)
    a = rng.integers(0,256,size=(240,300),dtype=np.uint8)
    b = np.roll(a,(5,-12),axis=(0,1))
    files = [str(tmp_path/name) for name in ('a.png','b.png')]
    for f,frame in zip(files,(a,b)):
        assert cv2.imwrite(f,frame)
    assert main(files) == 0
    answer = json.loads(capsys.readouterr().out)
    h = np.asarray(answer['sensed_to_reference'])
    p = h @ [100.,100.,1.]
    np.testing.assert_allclose(p[:2]/p[2],[88,105],atol=.5)
    assert main(files+['--exhaustive']) == 0
    full = json.loads(capsys.readouterr().out)
    assert full['attempt_count'] == 6
    assert full['attempts'][:answer['attempt_count']] == answer['attempts']
