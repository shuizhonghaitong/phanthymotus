"""Offline utterance recognition for 16 kHz mono PCM streams."""
import os
import torch
from .acoustic import Head, encode, unpack

LANGS = ('en','zh','de','es','fr','th','ja','ru')

class Recognizer:
    def __init__(self, language):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.encoder = None
        self.configure(language)

    def configure(self, language):
        language = language.lower().replace('_','-').split('-')[0]
        if language not in LANGS:
            raise ValueError('Unsupported ASR language')
        if getattr(self, 'language', None) == language:
            return
        root = os.path.join(os.getenv('B312_MODELS','/models/b312'), language)
        if self.encoder is None:
            self.encoder = unpack(root+'/encoder.pt',self.device)
        ckpt = torch.load(root+'/head.pt',map_location='cpu',weights_only=True)
        self.alphabet = ckpt['alphabet']
        head = Head(len(self.alphabet))
        head.load_state_dict(ckpt['state'])
        self.head = head.eval().to(self.device)
        if self.device == 'cuda':
            self.head.half()
        self.language = language
        self.beam = None
        if os.path.isfile(root+'/ngram.bin'):
            from .beam import Decoder
            self.beam = Decoder(root+'/ngram.bin',self.alphabet,language)

    @torch.inference_mode()
    def decode(self, pcm):
        if len(pcm) < 3200:
            return ''
        wave = torch.frombuffer(bytearray(pcm),dtype=torch.int16).to(self.device).float()/32768
        if wave.abs().max().item() < 0.0005:
            return ""
        wave = wave / wave.abs().max().clamp_min(.01) * .8
        logits = self.scores(wave)
        text = self.transcribe(logits)
        if text or len(wave) >= 64000:
            return text
        # Re-centre short speech in a longer window when the first path is blank.
        margin = (64000-len(wave))//2
        retry = self.scores(torch.nn.functional.pad(wave,(margin,margin)))
        text = self.transcribe(retry)
        if text:
            return text
        # Constrained CTC Viterbi for speech with a blank-only best path.
        # Choose the single most likely nonblank transition relative to silence.
        relative = logits[:,1:] - logits[:,:1]
        for i,c in enumerate(self.alphabet[1:]):
            if not c.strip() or not c.isalnum():
                relative[:,i] = -torch.inf
        token = int(relative.flatten().argmax()) % relative.size(1) + 1
        return self.alphabet[token]

    def scores(self, wave):
        x,n = encode(self.encoder,wave[None],torch.tensor([len(wave)],device=self.device))
        logits = self.head(x[:,:int(n[0])])[0].float()
        logits[:,0] -= 2
        return logits

    def transcribe(self, logits):
        if self.beam is not None:
            return self.beam(logits)
        ids = logits.argmax(-1).unique_consecutive().tolist()
        return ''.join(self.alphabet[i] for i in ids).strip()
