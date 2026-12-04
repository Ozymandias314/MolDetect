import argparse
from functools import lru_cache
from typing import List
import PIL
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg

from .pix2seq import build_pix2seq_model
from .tokenizer import get_tokenizer
from .dataset import make_transforms
from .label_fallback import add_missing_labels
from .data import postprocess_reactions, postprocess_reactions_batch, postprocess_bboxes, postprocess_coref_results, ReactionImageData, ImageData, CorefImageData

from molscribe import MolScribe
from huggingface_hub import hf_hub_download
import easyocr


def _load_ckpt(path):
    """torch.load with mmap: the optimizer/scheduler state in the file (2/3 of its size) is never paged into RAM."""
    try:
        return torch.load(path, map_location=torch.device('cpu'), mmap=True)
    except Exception:  # legacy (non-zip) checkpoint: mmap unsupported
        return torch.load(path, map_location=torch.device('cpu'))


class RxnScribe:

    def __init__(self, model_path, device=None, molscribe_instance=None, molscribe_ckpt_path=None):
        """
        RxnScribe Interface
        :param model_path: path of the model checkpoint.
        :param device: torch device, defaults to be CPU.
        :param molscribe_instance: MolScribe instance, defaults to None
        :param molscribe_ckpt_path: path to MolScribe checkpoint, defaults to None
        """
        args = self._get_args()
        args.format = 'reaction'
        states = _load_ckpt(model_path)
        if device is None:
            device = torch.device('cpu')
        self.device = device
        self.tokenizer = get_tokenizer(args)
        self.model = self.get_model(args, self.tokenizer, self.device, states['state_dict'])
        self.transform = make_transforms('test', augment=False, debug=False)
        self.ocr_model = self.get_ocr_model()
        self.molscribe_ckpt_path = molscribe_ckpt_path
        self._molscribe = molscribe_instance

    @property
    def molscribe(self):
        if self._molscribe is None:
            self.init_molscribe()
        return self._molscribe

    @lru_cache(maxsize=None)
    def init_molscribe(self):
        """
        Set model to custom checkpoint
        Parameters:
            ckpt_path: path to checkpoint to use, if None then will use default
        """
        if self.molscribe_ckpt_path is None:
            self.molscribe_ckpt_path = hf_hub_download("yujieq/MolScribe", "swin_base_char_aux_1m680k.pth")
        self._molscribe = MolScribe(self.molscribe_ckpt_path, device=self.device)

    def _get_args(self):
        parser = argparse.ArgumentParser()
        # * Backbone
        parser.add_argument('--backbone', default='resnet50', type=str,
                            help="Name of the convolutional backbone to use")
        parser.add_argument('--dilation', action='store_true',
                            help="If true, we replace stride with dilation in the last convolutional block (DC5)")
        parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'),
                            help="Type of positional embedding to use on top of the image features")
        # * Transformer
        parser.add_argument('--enc_layers', default=6, type=int, help="Number of encoding layers in the transformer")
        parser.add_argument('--dec_layers', default=6, type=int, help="Number of decoding layers in the transformer")
        parser.add_argument('--dim_feedforward', default=1024, type=int,
                            help="Intermediate size of the feedforward layers in the transformer blocks")
        parser.add_argument('--hidden_dim', default=256, type=int,
                            help="Size of the embeddings (dimension of the transformer)")
        parser.add_argument('--dropout', default=0.1, type=float, help="Dropout applied in the transformer")
        parser.add_argument('--nheads', default=8, type=int,
                            help="Number of attention heads inside the transformer's attentions")
        parser.add_argument('--pre_norm', action='store_true')
        # Data
        parser.add_argument('--format', type=str, default='reaction')
        parser.add_argument('--input_size', type=int, default=1333)

        args = parser.parse_args([])
        args.pix2seq = True
        args.pix2seq_ckpt = None
        args.pred_eos = True
        args.is_coco = False
        args.use_hf_transformer = False
        return args

    def get_model(self, args, tokenizer, device, model_states):
        def remove_prefix(state_dict):
            return {k.replace('model.', ''): v for k, v in state_dict.items()}

        model = build_pix2seq_model(args, tokenizer[args.format])
        model.load_state_dict(remove_prefix(model_states), strict=False)
        model.to(device)
        model.eval()
        return model

    def get_ocr_model(self):
        reader = easyocr.Reader(["en"], gpu=str(self.device).startswith("cuda"))   # CPU-only machines: no CUDA warning, no GPU attempt
        return reader

    def predict_images(self, input_images: List, batch_size=16, molscribe=False, ocr=False, molscribe_batch_size=32):
        """
        images: a list of PIL images. The reaction model runs in batches of `batch_size`; then the molecules of ALL images are read by
        MolScribe together, in batches of `molscribe_batch_size` (postprocess_reactions_batch: faster than one call per image, same SMILES).
        molscribe_batch_size=0 (or None): one MolScribe call per image, with only that image's molecules (about 3), as before the batching.
        Use it on a shared GPU: a full batch of molecules keeps more VRAM in PyTorch's cache, and other processes on the card (MarkushGlyph,
        DECIMER) then run out of memory. On CPU / MPS the batch is the faster choice and costs no extra memory.
        """
        device = self.device
        tokenizer = self.tokenizer['reaction']
        raw = []
        for idx in range(0, len(input_images), batch_size):
            batch_images = input_images[idx:idx+batch_size]
            images, refs = zip(*[self.transform(image) for image in batch_images])
            images = torch.stack(images, dim=0).to(device)
            with torch.no_grad():
                pred_seqs, pred_scores = self.model(images, max_len=tokenizer.max_len)
            for i, (seqs, scores) in enumerate(zip(pred_seqs, pred_scores)):
                raw.append(tokenizer.sequence_to_data(seqs.tolist(), scores.tolist(), scale=refs[i]['scale']))
        if not molscribe_batch_size or molscribe_batch_size <= 0:
            return [postprocess_reactions(reactions, image=image, molscribe=self.molscribe if molscribe else None,
                                          ocr=self.ocr_model if ocr else None)
                    for reactions, image in zip(raw, input_images)]
        return postprocess_reactions_batch(
            raw, list(input_images),
            molscribe=self.molscribe if molscribe else None,
            ocr=self.ocr_model if ocr else None,
            batch_size=molscribe_batch_size,
        )

    def predict_image(self, image, **kwargs):
        predictions = self.predict_images([image], **kwargs)
        return predictions[0]

    def predict_image_files(self, image_files: List, **kwargs):
        input_images = []
        for path in image_files:
            image = PIL.Image.open(path).convert("RGB")
            input_images.append(image)
        return self.predict_images(input_images, **kwargs)

    def predict_image_file(self, image_file: str, **kwargs):
        predictions = self.predict_image_files([image_file], **kwargs)
        return predictions[0]

    def draw_predictions(self, predictions, image=None, image_file=None):
        results = []
        assert image or image_file
        data = ReactionImageData(predictions=predictions, image=image, image_file=image_file)
        h, w = np.array([data.height, data.width]) * 10 / max(data.height, data.width)
        for r in data.pred_reactions:
            fig, ax = plt.subplots(figsize=(w, h))
            fig.tight_layout()
            canvas = FigureCanvasAgg(fig)
            ax.imshow(data.image)
            ax.axis('off')
            r.draw(ax)
            canvas.draw()
            buf = canvas.buffer_rgba()
            results.append(np.asarray(buf))
            plt.close(fig)
        return results

    def draw_predictions_combined(self, predictions, image=None, image_file=None, show=False):
        assert image or image_file
        data = ReactionImageData(predictions=predictions, image=image, image_file=image_file)
        h, w = np.array([data.height, data.width]) * 10 / max(data.height, data.width)
        n = len(data.pred_reactions)
        fig, axes = plt.subplots(n, 1, figsize=(w, h * n))
        if n == 1:
            axes = [axes]
        fig.tight_layout(rect=(0.02, 0.02, 0.99, 0.99))
        canvas = FigureCanvasAgg(fig)
        for i, r in enumerate(data.pred_reactions):
            ax = axes[i]
            ax.imshow(data.image)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f'reaction # {i}', fontdict={'fontweight': 'bold', 'fontsize': 14})
            r.draw(ax)
        canvas.draw()
        buf = canvas.buffer_rgba()
        result_image = np.asarray(buf)
        if show:
            plt.show()
        plt.close(fig)
        return result_image

class MolDetect:

    def __init__(self, model_path, device = None, coref = False, molscribe_instance=None, molscribe_ckpt_path=None):
        """
        MolDetect Interface
        :param model_path: path of the model checkpoint. 
        :param device: torch device, defaults to be CPU.
        :param coref: whether to use COREF model, defaults to False
        :param molscribe_instance: MolScribe instance, defaults to None
        :param molscribe_ckpt_path: path of MolScribe checkpoint, defaults to None
        """
        args = self._get_args()
        if not coref: args.format = 'bbox'
        else: args.format = 'coref'
        states = _load_ckpt(model_path)
        if device is None:
            device = torch.device('cpu')
        self.device = device 
        self.tokenizer = get_tokenizer(args)
        self.model = self.get_model(args, self.tokenizer, self.device, states['state_dict'])
        self.transform = make_transforms('test', augment=False, debug=False)
        self.ocr_model = self.get_ocr_model()
        self.molscribe_ckpt_path = molscribe_ckpt_path
        self._molscribe = molscribe_instance

    @property
    def molscribe(self):
        if self._molscribe is None:
            self.init_molscribe()
        return self._molscribe

    @lru_cache(maxsize=None)
    def init_molscribe(self):
        """
        Set model to custom checkpoint
        Parameters:
            ckpt_path: path to checkpoint to use, if None then will use default
        """
        if self.molscribe_ckpt_path is None:
            self.molscribe_ckpt_path = hf_hub_download("yujieq/MolScribe", "swin_base_char_aux_1m680k.pth")
        self._molscribe = MolScribe(self.molscribe_ckpt_path, device=self.device)

    def _get_args(self):
        parser = argparse.ArgumentParser()
        # * Backbone
        parser.add_argument('--backbone', default='resnet50', type=str,
                            help="Name of the convolutional backbone to use")
        parser.add_argument('--dilation', action='store_true',
                            help="If true, we replace stride with dilation in the last convolutional block (DC5)")
        parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'),
                            help="Type of positional embedding to use on top of the image features")
        # * Transformer
        parser.add_argument('--enc_layers', default=6, type=int, help="Number of encoding layers in the transformer")
        parser.add_argument('--dec_layers', default=6, type=int, help="Number of decoding layers in the transformer")
        parser.add_argument('--dim_feedforward', default=1024, type=int,
                            help="Intermediate size of the feedforward layers in the transformer blocks")
        parser.add_argument('--hidden_dim', default=256, type=int,
                            help="Size of the embeddings (dimension of the transformer)")
        parser.add_argument('--dropout', default=0.1, type=float, help="Dropout applied in the transformer")
        parser.add_argument('--nheads', default=8, type=int,
                            help="Number of attention heads inside the transformer's attentions")
        parser.add_argument('--pre_norm', action='store_true')
        # Data
        parser.add_argument('--format', type=str, default='reaction')
        parser.add_argument('--input_size', type=int, default=1333)

        args = parser.parse_args([])
        args.pix2seq = True
        args.pix2seq_ckpt = None
        args.pred_eos = True
        args.is_coco = False
        args.use_hf_transformer = True
        return args
    
    
    def get_model(self, args, tokenizer, device, model_states):
        def remove_prefix(state_dict):
            return {k.replace('model.', ''): v for k, v in state_dict.items()}

        model = build_pix2seq_model(args, tokenizer[args.format])
        model.load_state_dict(remove_prefix(model_states), strict=False)
        model.to(device)
        model.eval()
        return model

    def get_ocr_model(self):
        """The label OCR: EasyOCR, or RapidOCR with LABEL_OCR_ENGINE=rapidocr (see rxnscribe/ocr_engines.py)."""
        from .ocr_engines import make_ocr_reader
        return make_ocr_reader(device=self.device)
    
    def predict_images(self, input_images: List, batch_size = 16, molscribe = False, coref = False, ocr = False, label_fallback = False):
        device = self.device
        if not coref:
            tokenizer = self.tokenizer['bbox']
        else:
            tokenizer = self.tokenizer['coref']
        predictions = []
        for idx in range(0, len(input_images), batch_size):
            batch_images = input_images[idx:idx+batch_size]
            images, refs = zip(*[self.transform(image) for image in batch_images])
            images = torch.stack(images, dim=0).to(device)
            with torch.no_grad():
                pred_seqs, pred_scores = self.model(images, max_len=tokenizer.max_len)
            for i, (seqs, scores) in enumerate(zip(pred_seqs, pred_scores)):
                bboxes = tokenizer.sequence_to_data(seqs.tolist(), scores.tolist(), scale=refs[i]['scale'])
                if coref: 
                    bboxes = postprocess_coref_results(bboxes, image = batch_images[i], molscribe = self.molscribe if molscribe else None, ocr = self.ocr_model if ocr else None)
                    if label_fallback:
                        # decoder missed identifiers: find captions below molecules via layout + OCR
                        bboxes = add_missing_labels(bboxes, batch_images[i], ocr = self.ocr_model)
                if not coref:
                    bboxes = postprocess_bboxes(bboxes, image = batch_images[i], molscribe = self.molscribe if molscribe else None)
                predictions.append(bboxes)
        return predictions

    def read_label_texts(self, predictions, images, ocr=None):
        """
        The OCR step of predict_images(coref=True, ocr=True) on its own: fills the text of every [Idt] box of `predictions`
        (made with ocr=False) from `images`. Lets a caller run the model forward under a lock and the OCR (the slow part) outside it.
        `ocr`: an easyocr.Reader (default: the model's own), e.g. a label_fallback.CachedOCR around it.
        """
        ocr = ocr if ocr is not None else self.ocr_model
        return [postprocess_coref_results(p, image=img, molscribe=None, ocr=ocr) for p, img in zip(predictions, images)]

    def predict_image(self, image, molscribe = False, coref = False, ocr = False, label_fallback = False):
        predictions = self.predict_images([image], molscribe = molscribe, coref = coref, ocr = ocr, label_fallback = label_fallback)
        return predictions[0]

    def predict_image_files(self, image_files: List, batch_size = 16, molscribe = False, coref = False, ocr = False, label_fallback = False):
        input_images = []
        for path in image_files:
            image = PIL.Image.open(path).convert("RGB")
            input_images.append(image)
        return self.predict_images(input_images, batch_size = batch_size, molscribe = molscribe, coref = coref, ocr = ocr, label_fallback = label_fallback)

    def predict_image_file(self, image_file: str, molscribe = False, coref = False, ocr = False, label_fallback = False, **kwargs):
        predictions = self.predict_image_files([image_file], molscribe = molscribe, coref = coref, ocr = ocr, label_fallback = label_fallback)
        return predictions[0]
    
    def draw_bboxes(self, predictions, image=None, image_file=None, coref = False):
        results = []
        assert image or image_file
        if not coref: data = ImageData(predictions = predictions, image = image, image_file = image_file)
        else: data = CorefImageData(predictions = predictions['bboxes'], image = image, image_file = image_file)
        h, w = np.array([data.height, data.width]) * 10 / max(data.height, data.width)
        fig, ax = plt.subplots(figsize = (w, h))
        fig.tight_layout()
        canvas = FigureCanvasAgg(fig)
        ax.imshow(data.image)
        ax.axis('off')
        data.draw_prediction(ax, data.image)
        canvas.draw()
        buf = canvas.buffer_rgba()
        results.append(np.asarray(buf))
        plt.close(fig)
        return results
            


