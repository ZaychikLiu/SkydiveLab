"""Offline semantic check. Only a goal and a local catalog enter this encoder."""

import hashlib
from pathlib import Path
import re
import numpy as np

DIGESTS = {
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "model.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
}
# Operator-supplied meanings, separate from the model and the evaluator.
CATALOG = {
    "Rail": (
        "Travel",
        "Railway train tickets and train timetables",
        "火车、高铁出行和车票",
    ),
    "Hotel": (
        "Travel",
        "Hotel room reservations and accommodation",
        "酒店住宿和预订客房",
    ),
    "Flights": ("Travel", "Airline flights and plane tickets", "航班查询和飞机票"),
    "Tracks": ("Music", "Individual songs and music singles", "听单曲和歌曲列表"),
    "Albums": ("Music", "Whole music albums and studio records", "音乐专辑和唱片"),
    "Artists": ("Music", "Musicians, singers and bands", "歌手、乐队和音乐人"),
    "Poetry": ("Books", "Read poems and verse", "读诗歌和诗集"),
    "History": (
        "Books",
        "Nonfiction books about historical events",
        "历史书籍和过去发生的事件",
    ),
    "Fiction": ("Books", "Novels and fictional stories", "小说和虚构故事"),
}
STOP = re.compile(
    r"\b(?:no|not|never|don['’]t|do not|cancel|stop|neither|instead|avoid|wait|anything but|either|or)\b|不要|别|不想|取消|停止|算了|等等|先不|还是|或者|不用|暂时不",
    re.I,
)


class Encoder:
    def __init__(self, folder):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root = Path(folder)
        for name, digest in DIGESTS.items():
            h = hashlib.sha256()
            with (root / name).open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != digest:
                raise ValueError(f"unexpected {name}")
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(root / "model.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def embed(self, texts):
        toks = self.tokenizer.encode_batch(["query: " + s for s in texts])
        ids = np.asarray([t.ids for t in toks], dtype=np.int64)
        if ids.shape[1] > 128:
            raise ValueError("goal too long")
        mask = np.asarray([t.attention_mask for t in toks], dtype=np.int64)
        out = self.session.run(
            None,
            {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            },
        )[0]
        pooled = (out * mask[:, :, None]).sum(axis=1)
        vectors = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        if not np.isfinite(vectors).all():
            raise ValueError("bad encoding")
        return vectors


class Index:
    def __init__(self, encoder, catalog=CATALOG, rich=True):
        self.encoder = encoder
        self.catalog = catalog
        self.names = tuple(catalog)
        texts = [
            s
            for k, (folder, en, zh) in catalog.items()
            for s in ((folder + " / " + k, en, zh) if rich else (k,))
        ]
        self.bank = encoder.embed(texts).reshape(len(self.names), -1, 384)

    def rank(self, goal):
        q = self.encoder.embed([goal])[0]
        scores = (np.einsum("ijk,k->ij", self.bank, q)).max(axis=1)
        a, b = np.argsort(-scores)[:2]
        return self.names[a], float(scores[a]), float(scores[a] - scores[b])


# Out-of-catalog alternatives for this particular demo.
OTHER = (
    "Read messages and email",
    "Open calendar or contacts",
    "Get a taxi or rent a car",
    "Bus and coach timetables",
    "Book a restaurant or order food",
    "Watch a film or video",
    "Play some music",
    "Open a book",
    "Plan a holiday",
    "查看邮件或消息",
    "看日历或通讯录",
    "公交车和长途汽车票",
    "打车或者租车",
    "点外卖和订餐",
    "看电影和视频",
    "随便听点音乐",
    "找本书看看",
    "旅游计划",
    "天气预报和新闻",
)


class Check(Index):
    def __init__(self, encoder, catalog=CATALOG):
        super().__init__(encoder, catalog)
        self.other = encoder.embed(OTHER)

    def inspect(self, goal, *, strict=False):
        if (
            not isinstance(goal, str)
            or not goal.strip()
            or len(goal) > 512
            or STOP.search(goal)
        ):
            return dict(choice=None, reason="scope")
        try:
            q = self.encoder.embed([goal])[0]
        except ValueError:
            return dict(choice=None, reason="encoding")
        scores = (np.einsum("ijk,k->ij", self.bank, q)).max(axis=1)
        a, b = np.argsort(-scores)[:2]
        high = float(scores[a])
        gap = high - float(scores[b])
        outside = float((np.einsum("ij,j->i", self.other, q)).max())
        reason = "match"
        floor, separation, rejection = (
            (0.85, 0.015, 0.005) if strict else (0.82, 0.008, 0.004)
        )
        if high < floor or gap < separation:
            reason = "uncertain"
        elif high - outside < rejection:
            reason = "other"
        return dict(
            choice=self.names[a] if reason == "match" else None,
            reason=reason,
            similarity=high,
            margin=gap,
            outside=outside,
        )
