import onnx
import cv2
import numpy as np
import onnxruntime
from onnx import numpy_helper
from insightface.utils import face_align


def _create_session(model_file, providers=None):
    if not providers:
        return onnxruntime.InferenceSession(model_file, None)

    provider_names = []
    provider_options = []
    for provider in providers:
        if isinstance(provider, tuple):
            provider_names.append(provider[0])
            provider_options.append(provider[1])
        else:
            provider_names.append(provider)
            provider_options.append({})

    return onnxruntime.InferenceSession(
        model_file,
        providers=provider_names,
        provider_options=provider_options,
    )


class INSwapper():
    def __init__(self, model_file=None, session=None, providers=None):
        self.model_file = model_file
        self.session = session
        model = onnx.load(self.model_file)
        graph = model.graph
        self.emap = numpy_helper.to_array(graph.initializer[-1])
        self.input_mean = 0.0
        self.input_std = 255.0
        if self.session is None:
            self.session = _create_session(self.model_file, providers)
        inputs = self.session.get_inputs()
        self.input_names = []
        for inp in inputs:
            self.input_names.append(inp.name)
        outputs = self.session.get_outputs()
        output_names = []
        for out in outputs:
            output_names.append(out.name)
        self.output_names = output_names
        assert len(self.output_names)==1
        output_shape = outputs[0].shape
        input_cfg = inputs[0]
        input_shape = input_cfg.shape
        self.input_shape = input_shape
        print('inswapper-shape:', self.input_shape)
        self.input_size = tuple(input_shape[2:4][::-1])

    def forward(self, img, latent):
        img = (img - self.input_mean) / self.input_std
        pred = self.session.run(self.output_names, {self.input_names[0]: img, self.input_names[1]: latent})[0]
        return pred

    def get(self, img, target_face, source_face, paste_back=True):
        aimg, M = face_align.norm_crop2(img, target_face.kps, self.input_size[0])
        blob = cv2.dnn.blobFromImage(
            aimg,
            1.0 / self.input_std,
            self.input_size,
            (self.input_mean, self.input_mean, self.input_mean),
            swapRB=True,
        )
        latent = source_face.normed_embedding.reshape((1, -1))
        latent = np.dot(latent, self.emap)
        latent /= np.linalg.norm(latent)
        pred = self.session.run(
            self.output_names,
            {self.input_names[0]: blob, self.input_names[1]: latent},
        )[0]
        img_fake = pred.transpose((0, 2, 3, 1))[0]
        bgr_fake = np.clip(255 * img_fake, 0, 255).astype(np.uint8)[:, :, ::-1]

        if not paste_back:
            return bgr_fake, M

        target_img = img
        target_h, target_w = target_img.shape[:2]
        face_h, face_w = aimg.shape[:2]
        inverse_matrix = cv2.invertAffineTransform(M)

        corners = np.array(
            [[0, 0], [face_w, 0], [face_w, face_h], [0, face_h]],
            dtype=np.float64,
        )
        dst_corners = (inverse_matrix @ np.hstack([corners, np.ones((4, 1), dtype=np.float64)]).T).T

        x_min = int(np.floor(dst_corners[:, 0].min()))
        x_max = int(np.ceil(dst_corners[:, 0].max()))
        y_min = int(np.floor(dst_corners[:, 1].min()))
        y_max = int(np.ceil(dst_corners[:, 1].max()))

        out_face_w = max(1, x_max - x_min)
        out_face_h = max(1, y_max - y_min)
        mask_size = max(1, int(np.sqrt(out_face_w * out_face_h)))

        blur_k = max(mask_size // 20, 5)
        pad = blur_k + 4
        x_min = max(0, x_min - pad)
        y_min = max(0, y_min - pad)
        x_max = min(target_w, x_max + pad)
        y_max = min(target_h, y_max + pad)
        roi_w = x_max - x_min
        roi_h = y_max - y_min
        if roi_w <= 0 or roi_h <= 0:
            return target_img

        inverse_matrix_roi = inverse_matrix.copy()
        inverse_matrix_roi[0, 2] -= x_min
        inverse_matrix_roi[1, 2] -= y_min

        scale = face_w / out_face_w
        erode_k_out = max(mask_size // 10, 10)
        erode_k_aligned = max(int(round(erode_k_out * scale)), 3)
        if erode_k_aligned % 2 == 0:
            erode_k_aligned += 1

        blur_k_out = max(mask_size // 20, 5)
        blur_k_aligned = max(int(round(blur_k_out * scale)), 3)
        if blur_k_aligned % 2 == 0:
            blur_k_aligned += 1

        img_mask_aligned = np.full((face_h, face_w), 255, dtype=np.float32)
        img_mask_aligned[:2, :] = 0
        img_mask_aligned[-2:, :] = 0
        img_mask_aligned[:, :2] = 0
        img_mask_aligned[:, -2:] = 0
        kernel = np.ones((erode_k_aligned, erode_k_aligned), np.uint8)
        img_mask_aligned = cv2.erode(img_mask_aligned, kernel, iterations=1)
        img_mask_aligned = cv2.GaussianBlur(
            img_mask_aligned,
            (blur_k_aligned, blur_k_aligned),
            0,
        )
        img_mask_aligned /= 255.0

        bgr_fake_roi = cv2.warpAffine(
            bgr_fake,
            inverse_matrix_roi,
            (roi_w, roi_h),
            borderValue=0.0,
        )
        img_mask_roi = cv2.warpAffine(
            img_mask_aligned,
            inverse_matrix_roi,
            (roi_w, roi_h),
            borderValue=0.0,
        )
        img_mask_roi = np.clip(img_mask_roi, 0.0, 1.0)[:, :, np.newaxis]
        target_roi = target_img[y_min:y_max, x_min:x_max].astype(np.float32)
        blended = img_mask_roi * bgr_fake_roi.astype(np.float32) + (1.0 - img_mask_roi) * target_roi

        result = target_img.copy()
        result[y_min:y_max, x_min:x_max] = blended.astype(np.uint8)
        return result
