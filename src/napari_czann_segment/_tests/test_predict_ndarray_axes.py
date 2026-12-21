from types import SimpleNamespace

import dask.array as da
import numpy as np
import pytest
from czmodel import ModelType

from napari_czann_segment import predict
from napari_czann_segment.utils import TileMethod


class DummyInferencer:
    def __init__(self, model_path, batch_size):
        self.model_path = model_path
        self.batch_size = batch_size


def test_predict_ndarray_uses_model_scaling_and_keeps_yxc(monkeypatch):
    model_md = SimpleNamespace(
        input_shape=[4, 4, 3],
        min_overlap=[1, 1],
        scaling=False,
    )
    calls = []

    def fake_extract(path, target_dir):
        return model_md, target_dir / "model.onnx", False, []

    def fake_predict_tiles2d(
        img2d,
        model_md,
        inferencer,
        min_border_width,
        do_rescale,
        use_gpu,
        tiling_method,
        merge_window,
        convert_rgb_to_bgr,
    ):
        calls.append((img2d.shape, do_rescale))
        return np.zeros(img2d.shape[:2], dtype=img2d.dtype)

    monkeypatch.setattr(predict, "extract_czseg_model", fake_extract)
    monkeypatch.setattr(predict, "OnnxInferencer", DummyInferencer)
    monkeypatch.setattr(predict, "predict_tiles2d", fake_predict_tiles2d)

    img = np.zeros((8, 9, 3), dtype=np.uint8)

    _, seg = predict.predict_ndarray("model.czseg", img)

    assert seg.shape == (8, 9)
    assert calls == [((8, 9, 3), False)]


def test_predict_ndarray_preserves_stacked_yxc_output_shape(monkeypatch):
    model_md = SimpleNamespace(
        input_shape=[4, 4, 3],
        min_overlap=[1, 1],
        scaling=True,
    )
    calls = []

    def fake_extract(path, target_dir):
        return model_md, target_dir / "model.onnx", False, []

    def fake_predict_tiles2d(
        img2d,
        model_md,
        inferencer,
        min_border_width,
        do_rescale,
        use_gpu,
        tiling_method,
        merge_window,
        convert_rgb_to_bgr,
    ):
        calls.append((img2d.shape, do_rescale))
        return np.zeros(img2d.shape[:2], dtype=img2d.dtype)

    monkeypatch.setattr(predict, "extract_czseg_model", fake_extract)
    monkeypatch.setattr(predict, "OnnxInferencer", DummyInferencer)
    monkeypatch.setattr(predict, "predict_tiles2d", fake_predict_tiles2d)

    img = np.zeros((1, 2, 8, 9, 3), dtype=np.uint8)

    _, seg = predict.predict_ndarray("model.czseg", img)

    assert seg.shape == (1, 2, 8, 9)
    assert calls == [
        ((8, 9, 3), True),
        ((8, 9, 3), True),
    ]


def test_predict_ndarray_treats_missing_scaling_metadata_as_rescale(monkeypatch):
    model_md = SimpleNamespace(
        input_shape=[4, 4, 1],
        min_overlap=[1, 1],
        scaling=None,
    )
    calls = []

    def fake_extract(path, target_dir):
        return model_md, target_dir / "model.onnx"

    def fake_predict_tiles2d(
        img2d,
        model_md,
        inferencer,
        min_border_width,
        do_rescale,
        use_gpu,
        tiling_method,
        merge_window,
        convert_rgb_to_bgr,
    ):
        calls.append((img2d.shape, do_rescale))
        return np.zeros(img2d.shape, dtype=img2d.dtype)

    monkeypatch.setattr(predict, "extract_czann_model", fake_extract)
    monkeypatch.setattr(predict, "OnnxInferencer", DummyInferencer)
    monkeypatch.setattr(predict, "predict_tiles2d", fake_predict_tiles2d)

    img = np.zeros((8, 9), dtype=np.uint16)

    _, seg = predict.predict_ndarray("model.czann", img)

    assert seg.shape == (8, 9)
    assert calls == [((8, 9), True)]


@pytest.mark.parametrize("shape", [(13, 17), (13, 17, 1), (13, 17, 3), (3, 5, 3)])
@pytest.mark.parametrize("model_type", [ModelType.REGRESSION, ModelType.SINGLE_CLASS_SEMANTIC_SEGMENTATION])
def test_ryomen_preserves_spatial_output_and_color_channels(shape, model_type):
    channels = shape[-1] if len(shape) == 3 else 1
    model_md = SimpleNamespace(input_shape=[8, 10, channels], model_type=model_type)
    image = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)

    class IdentityInferencer:
        batch_size = 3

        def predict(self, tiles, use_gpu=False):
            assert all(tile.shape == (8, 10, channels) for tile in tiles)
            if model_type == ModelType.REGRESSION:
                return [tile[..., :1] for tile in tiles]
            return [np.stack((1 - tile[..., 0] % 2, tile[..., 0] % 2), axis=-1) for tile in tiles]

    expected = image if image.ndim == 2 else image[..., 0]
    if model_type == ModelType.SINGLE_CLASS_SEMANTIC_SEGMENTATION:
        expected = expected % 2 + 1
    result = predict.predict_tiles2d(
        image, model_md, IdentityInferencer(), min_border_width=2,
        do_rescale=False, tiling_method=TileMethod.RYOMEN,
    )
    np.testing.assert_array_equal(result, expected)


def test_ryomen_handles_lazy_color_arrays():
    image = np.arange(13 * 17 * 3, dtype=np.uint16).reshape(13, 17, 3)
    model_md = SimpleNamespace(input_shape=[8, 10, 3], model_type=ModelType.REGRESSION)

    class IdentityInferencer:
        batch_size = 3

        def predict(self, tiles, use_gpu=False):
            assert all(tile.shape == (8, 10, 3) for tile in tiles)
            return [tile[..., :1] for tile in tiles]

    result = predict.predict_tiles2d(
        da.from_array(image, chunks=(5, 6, 3)), model_md, IdentityInferencer(),
        min_border_width=2, do_rescale=False, tiling_method=TileMethod.RYOMEN,
    )
    np.testing.assert_array_equal(result, image[..., 0])


def test_default_tiler_follows_cztile_availability():
    expected = TileMethod.CZTILE if predict.CZTILE_AVAILABLE else TileMethod.RYOMEN
    assert predict.DEFAULT_TILE_METHOD is expected
    assert expected in predict.AVAILABLE_TILE_METHODS
    assert (TileMethod.CZTILE in predict.AVAILABLE_TILE_METHODS) == predict.CZTILE_AVAILABLE


def test_explicit_cztile_request_reports_missing_dependency(monkeypatch):
    monkeypatch.setattr(predict, "CZTILE_AVAILABLE", False)
    model_md = SimpleNamespace(input_shape=[8, 8, 1], model_type=ModelType.REGRESSION)
    inferencer = SimpleNamespace(batch_size=1)
    with pytest.raises(RuntimeError, match="requires the cztile package"):
        predict.predict_tiles2d(
            np.zeros((8, 8), dtype=np.uint8), model_md, inferencer,
            tiling_method=TileMethod.CZTILE,
        )
