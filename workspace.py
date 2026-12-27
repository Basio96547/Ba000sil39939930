"""مساحة العمل: مكان واحد تتنافس فيه أجزاء المخ، وما يفوز يصل إليها كلها.

    الحُصين (`Places`)     يحفظ ما رآه الجسد من مرة واحدة، ومكانه بالنسبة إلى البيت، ويقترح كل مكان يتذكره
    العادة (`motor.py`)     تقترح أن يستمر الجسد بما اعتاده، بلا هدف بعيد
    المنافسة (`Workspace`) شبكة تقدّر كم يريح كل اقتراح كل حاجة. تعلّمت من راحة الجسد وحدها (`train_workspace.py`)
    القشرة الجبهية (`Route`) تتلقى الفائز هدفًا، وترسم إليه الطريق على الخريطة المتذكَّرة

الأوزان في weights/workspace.npz. لا قاعدة هنا تقول «إن عطشت فاذهب إلى الماء»: الشبكة ترى ما في المكان وحال الجسد،
وتعلّمت الباقي. وما تقوله أرقام تُقاس من الخارج، وليست دليلًا على وعي.

كل شيء دفعات: الصف الواحد جسد واحد.
"""

from __future__ import annotations

import numpy as np

from awareness import AT, NEEDS
from motor import SMELLS
from nafs import forward
from pfc import world as maze
from pfc.cortex import ENOUGH, PATIENCE, Prefrontal, confidence, thoughts

REACH = 16  # أبعد مكان عن البيت يتسع له الحُصين
SIDE = 2 * REACH + 1
ROWS = 64  # أكثر ما يتنافس معًا: العادة، ثم أقرب الأماكن
WALL, WATER, THORN, SHELTER, BUSH, RED, PURPLE, NOVEL = range(8)  # قنوات البصر بترتيب عالم زبير
WORTH_RECALL = (WATER, SHELTER, BUSH, NOVEL)  # ما ليس أرضًا خالية ولا عائقًا
AROUND = np.arange(5) - 2
#: من حركات القشرة الجبهية (أعلى، أسفل، يسار، يمين) إلى أرقام awareness.ACTIONS
TO_ACTION = np.array([1, 3, 4, 2])

OFFER = {
    "النوع": ("عادة", "مكان مجهول"),
    "فيه": ("ماء", "بيت", "شجيرة", "ثمرة حمراء", "ثمرة بنفسجية", "شيء جديد"),
    "كان فيه": ("ثمرة حمراء", "ثمرة بنفسجية"),
    "متى رآه": ("منذ",),
    "البعد": ("قريب", "بعيد"),
    "الرائحة نحوه": SMELLS,
    "فاز قبل لحظة": ("نعم", "تقدير القشرة الجبهية لطريقه"),
    "العادة تعد براحة": NEEDS,
    "الجسد": NEEDS,
    "الحال": ("ضوء", "تحته بيت", "ينتهي"),
}
X_NAMES = tuple(f"{part}: {name}" for part, names in OFFER.items() for name in names)
_ends = np.cumsum([len(v) for v in OFFER.values()])
COL = {k: slice(int(e - len(v)), int(e)) for (k, v), e in zip(OFFER.items(), _ends, strict=True)}
_SHELTER_HERE = AT["vision"].start + SHELTER * 25 + 12


class Places:
    """ذاكرة المكان: ما رآه في كل خانة، ومتى. تُكتب من مرة واحدة بلا تدريب، وتُقرأ بالمكان."""

    def __init__(self, bodies: int) -> None:
        shape = (bodies, SIDE, SIDE)
        self.what = np.zeros((*shape, 8), np.float32)
        self.colour = np.zeros((*shape, 2), np.float32)  # هل حملت الشجيرة يومًا ثمرة من هذا اللون؟
        self.when = np.full(shape, -1, np.int32)  # -1: لم يره قط

    def forget(self, body: int) -> None:
        self.what[body], self.colour[body], self.when[body] = 0, 0, -1

    def see(self, senses: np.ndarray, here: np.ndarray, now: int) -> np.ndarray:
        """here (N, 2): شرقًا وجنوبًا من البيت. ويعيد لكل جسد هل تغيّر ما يُمشى عليه في خريطته."""
        n = len(senses)
        vision = senses[:, AT["vision"]].reshape(n, 8, 5, 5).transpose(0, 2, 3, 1)
        y = np.clip(here[:, 1, None, None] + AROUND[:, None] + REACH, 0, SIDE - 1)
        x = np.clip(here[:, 0, None, None] + AROUND[None, :] + REACH, 0, SIDE - 1)
        body, y, x = np.broadcast_arrays(np.arange(n)[:, None, None], y, x)
        seen = senses[:, AT["vision_mask"]].reshape(n, 5, 5) > 0
        body, y, x, new = body[seen], y[seen], x[seen], vision[seen]
        # في الظلام تُرى الثمرة ولا يُرى لونها، فيبقى اللون الذي رآه في الضوء
        dim = (new[:, RED] > 0) & (new[:, PURPLE] > 0)
        known = self.colour[body, y, x]
        new[:, RED : PURPLE + 1] = np.where((dim & known.any(1))[:, None], known, new[:, RED : PURPLE + 1])
        fresh = self.when[body, y, x] < 0
        self.what[body, y, x] = new
        sure = np.where(dim[:, None], 0, new[:, RED : PURPLE + 1])
        self.colour[body, y, x] = np.maximum(known, sure)
        self.when[body, y, x] = now
        changed = np.zeros(n, bool)
        changed[body[fresh]] = True
        return changed

    def unseen_edge(self) -> np.ndarray:
        """خانات لم يرها، وبجانبها أرض رآها ويمكن المشي عليها."""
        ground = (self.when >= 0) & (self.what[..., WALL] == 0) & (self.what[..., WATER] == 0)
        near = np.zeros_like(ground)
        near[:, 1:] |= ground[:, :-1]
        near[:, :-1] |= ground[:, 1:]
        near[:, :, 1:] |= ground[:, :, :-1]
        near[:, :, :-1] |= ground[:, :, 1:]
        return near & (self.when < 0)


def offers(
    places: Places,
    senses: np.ndarray,
    here: np.ndarray,
    now: int,
    promise: np.ndarray,
    end: np.ndarray,
    last: np.ndarray,
    last_value: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """كل ما يتنافس الآن ← الصفات (N, ROWS, X)، والخانة (N, ROWS, 2) شرقًا وجنوبًا، وهل الصف موجود (N, ROWS).

    الصف 0 هو العادة، ومعها `promise` (N, 7): كم تعد به كل حاجة. و`last` خانة الفائز السابق، و`last_value` تقدير القشرة
    الجبهية لطريقه.
    """
    n, rows = len(senses), np.arange(len(senses))[:, None]
    edge = places.unseen_edge()
    can = edge | (places.what[..., WORTH_RECALL] > 0).any(-1)
    axis = np.arange(SIDE) - REACH
    far = np.abs(axis[None, :, None] - here[:, 1, None, None]) + np.abs(axis[None, None, :] - here[:, 0, None, None])
    # ما بلغه ليس اقتراحًا: هناك تتصرف العادة. والماء يُبلغ من جانبه
    can &= far > (places.what[..., WATER] > 0)
    order = np.where(can, far, 999).reshape(n, -1)
    pick = np.argpartition(order, ROWS - 1, 1)[:, : ROWS - 1]
    far = np.take_along_axis(order, pick, 1)
    y, x = np.divmod(pick, SIDE)
    cell = np.zeros((n, ROWS, 2), np.int64)
    cell[:, 1:] = np.stack([x, y], 2) - REACH
    there = np.ones((n, ROWS), bool)
    there[:, 1:] = far < 999

    out = np.zeros((n, ROWS, len(X_NAMES)), np.float32)
    out[:, 0, COL["النوع"].start] = 1
    out[:, 0, COL["العادة تعد براحة"]] = promise
    place = out[:, 1:]
    place[..., COL["النوع"].start + 1] = edge[rows, y, x]
    place[..., COL["فيه"]] = places.what[rows, y, x][..., [WATER, SHELTER, BUSH, RED, PURPLE, NOVEL]]
    place[..., COL["كان فيه"]] = places.colour[rows, y, x]
    age = np.where(places.when[rows, y, x] < 0, 0, now - places.when[rows, y, x])
    place[..., COL["متى رآه"].start] = np.minimum(age / 200, 2)
    place[..., COL["البعد"]] = np.stack([np.exp(-far / 4), np.minimum(far, 40) / 16], 2)
    smell = np.log(senses[:, AT["smell"]].reshape(n, len(SMELLS), 5) + 0.01)
    toward = (cell[:, 1:] - here[:, None]) / np.maximum(far, 1)[..., None]  # (N, M, 2)
    slope = np.stack([smell[:, :, 2] - smell[:, :, 4], smell[:, :, 3] - smell[:, :, 1]], 1)  # شرق−غرب، جنوب−شمال
    place[..., COL["الرائحة نحوه"]] = np.clip(toward @ slope, -3, 3)
    same = (cell[:, 1:] == last[:, None]).all(2)
    place[..., COL["فاز قبل لحظة"]] = np.stack([same, same * last_value[:, None]], 2)
    out[..., COL["الجسد"]] = senses[:, None, AT["body"]]
    state = np.stack([senses[:, AT["brightness"].start], senses[:, _SHELTER_HERE], end], 1)
    out[..., COL["الحال"]] = state[:, None]
    out[~there] = 0
    return out, cell, there


def worth(p: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """كم يريح كل اقتراح كل حاجة: (..., X) ← (..., 7)."""
    rows = (x.reshape(-1, x.shape[-1]) - p["x_mean"]) / p["x_std"]
    return forward(p, rows)[1].reshape(*x.shape[:-1], len(NEEDS))


def compete(p: dict[str, np.ndarray], x: np.ndarray, there: np.ndarray) -> np.ndarray:
    """رقم الصف الفائز لكل جسد."""
    return np.where(there, worth(p, x).sum(2), -np.inf).argmax(1)


class Route:
    """القشرة الجبهية ترسم الطريق إلى الفائز. ترى الخريطة المتذكَّرة وحدها، وما لم يره تعدّه أرضًا تُمشى."""

    def __init__(self, cortex: Prefrontal, bodies: int) -> None:
        self.p = cortex.p
        cortex.memory = None
        cortex.hear(np.array([[1, 0, 0, 1]], np.float32))  # «الصندوق الأول لك»
        self.goal_kept = cortex.memory
        self.go = np.zeros((bodies, SIDE, SIDE), np.int8)  # الحركة من كل خانة
        self.value = np.zeros((bodies, SIDE, SIDE), np.float32)

    def plan(self, places: Places, body: np.ndarray, here: np.ndarray, goal: np.ndarray) -> None:
        """body (B,) أرقام أجساد، وhere وgoal (B, 2)."""
        if not len(body):
            return
        rows, g = np.arange(len(body)), goal + REACH
        # نافذة لكل جسد تبدأ من أول ما يعرفه، ومعها خانة مجهولة من كل جهة، وتتسع كلها لأوسعهم
        known = places.when[body] >= 0
        known[rows, g[:, 1], g[:, 0]] = True
        lines = [known.any(2), known.any(1)]  # صفوفه ثم أعمدته
        first = [np.maximum(v.argmax(1) - 1, 0) for v in lines]
        final = [np.minimum(SIDE - v[:, ::-1].argmax(1), SIDE - 1) for v in lines]
        height, width = (int((b - a).max()) + 1 for a, b in zip(first, final, strict=True))
        y0, x0 = (np.minimum(a, SIDE - n) for a, n in zip(first, (height, width), strict=True))
        window = (
            body[:, None, None],
            (y0[:, None] + np.arange(height))[:, :, None],
            (x0[:, None] + np.arange(width))[:, None],
        )
        what = places.what[window]
        grid = np.zeros((*what.shape[:3], maze.FEATURES), np.float32)
        gy, gx = g[:, 1] - y0, g[:, 0] - x0
        grid[..., maze.WALL] = (what[..., WALL] > 0) | (what[..., WATER] > 0)
        grid[..., maze.ICE] = what[..., THORN]
        grid[..., maze.HAS_KEY] = 1
        grid[rows, gy, gx, maze.WALL], grid[rows, gy, gx, maze.BOX] = 0, 1
        at = (here[:, 1] + REACH - y0) * width + here[:, 0] + REACH - x0
        memory, done = np.repeat(self.goal_kept, len(body), 0), np.zeros(len(body), bool)
        go, value = (np.zeros(grid.shape[:3], np.float32) for _ in range(2))
        for k, (q, inner) in enumerate(thoughts(self.p, grid, memory)):
            sure = confidence(self.p, inner.reshape(len(body), -1, inner.shape[-1])[rows, at]).min(1)
            stop = ~done & ((sure >= ENOUGH) | (k == PATIENCE))
            go[stop], value[stop] = q[stop].argmax(-1), q[stop].max(-1)
            done |= stop
            if done.all():
                break
        self.go[window], self.value[window] = go, value

    def step(self, body: np.ndarray, here: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """الفعل من مكان كل جسد، وتقدير الطريق."""
        y, x = here[:, 1] + REACH, here[:, 0] + REACH
        return TO_ACTION[self.go[body, y, x]], self.value[body, y, x]
