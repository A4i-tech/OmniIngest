from __future__ import annotations

from ..core.ocr import LayoutBlock
from ..pdf import Rect, intersect

NOT_JUMPED_OVER = ("image", "caption", "header", "footer")
COLUMN_WIDTH_SHARE = 2 / 3


def _overlap_x(a: Rect, b: Rect) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0])


def _centre_y(box: Rect) -> float:
    return (box[1] + box[3]) / 2


def _above(a: Rect, b: Rect) -> bool:
    return _overlap_x(a, b) and _centre_y(a) <= b[1] and a[3] <= _centre_y(b)


def belongs_under(text: Rect, image: Rect) -> bool:
    slack = 0.1 * (image[2] - image[0])
    inside = image[0] - slack <= text[0] and text[2] <= image[2] + slack
    return inside and 0 <= text[1] - image[3] <= (image[3] - image[1]) / 2


def _in_other_column(text: Rect, image: Rect, texts: list[Rect]) -> bool:
    under = min((box for box in texts if _above(image, box)), key=lambda box: box[1], default=None)
    if under is None or _overlap_x(text, image) or _overlap_x(text, under):
        return False
    beside = any(_overlap_x(box, text) and not _overlap_x(box, image) and min(box[3], image[3]) > max(box[1], image[1]) for box in texts)
    return beside and under[2] - under[0] >= COLUMN_WIDTH_SHARE * (text[2] - text[0])


def reading_order(blocks: list[LayoutBlock]) -> list[int]:
    boxes = [block.bbox for block in blocks]
    images = [index for index, block in enumerate(blocks) if block.type == "image"]
    left = list(range(len(blocks)))
    for image in images:
        inside = [index for index in left if index not in images and intersect(boxes[index], boxes[image]) == boxes[index]]
        if len(inside) == 1:
            left.remove(image)
            left.insert(left.index(inside[0]) + 1, image)
    order: list[int] = []
    while left:
        first = left[0]
        while above := [i for i in left if _above(boxes[i], boxes[first]) and not _above(boxes[first], boxes[i])]:
            first = above[0]
        left.remove(first)
        order.append(first)

    def jumped_over(index: int, image: int) -> bool:
        if blocks[index].type in NOT_JUMPED_OVER or boxes[index][1] <= _centre_y(boxes[image]):
            return False
        if _in_other_column(boxes[index], boxes[image], [box for block, box in zip(blocks, boxes, strict=True) if block.type not in NOT_JUMPED_OVER]):
            return False
        label_of_another = any(belongs_under(boxes[index], boxes[other]) for other in images if other != image)
        return _overlap_x(boxes[index], boxes[image]) or not label_of_another

    for image in [index for index in order if index in images]:
        position = order.index(image)
        start = max((i + 1 for i in range(position) if _above(boxes[order[i]], boxes[image])), default=0)
        target = next((i for i in range(start, position) if jumped_over(order[i], image)), position)
        order.insert(target, order.pop(position))

    for caption, figure in caption_pairs(blocks).items():
        start, end = sorted((order.index(caption), order.index(figure)))
        if figure not in images or all(index in images for index in order[start + 1 : end]):
            continue
        order.remove(figure)
        order.insert(order.index(caption) + (boxes[figure][1] >= boxes[caption][1]), figure)
    return order


def _pairs_on_one_side(blocks: list[LayoutBlock], kind: str, figures_above: bool) -> tuple[dict[int, int], float]:
    candidates = []
    for i, caption in enumerate(blocks):
        for j, figure in enumerate(blocks):
            if caption.type != "caption" or figure.type != kind or not _overlap_x(caption.bbox, figure.bbox):
                continue
            upper, lower = (figure.bbox, caption.bbox) if figures_above else (caption.bbox, figure.bbox)
            gap = max(lower[1] - upper[3], 0)
            if (_centre_y(figure.bbox) < _centre_y(caption.bbox)) == figures_above and gap <= 2 * (caption.bbox[3] - caption.bbox[1]):
                candidates.append((gap, i, j))
    pairs: dict[int, int] = {}
    total = 0.0
    for gap, i, j in sorted(candidates):
        if i not in pairs and j not in pairs.values():
            pairs[i] = j
            total += gap
    return pairs, total


def caption_pairs(blocks: list[LayoutBlock]) -> dict[int, int]:
    def gap(caption: int, figure: int) -> float:
        a, b = blocks[caption].bbox, blocks[figure].bbox
        return max(a[1] - b[3], b[1] - a[3], 0)

    pairs: dict[int, int] = {}
    for kind in ("table", "image"):
        sides = [_pairs_on_one_side(blocks, kind, figures_above) for figures_above in (True, False)]
        found = max(sides, key=lambda side: (len(side[0]), -side[1]))[0]
        pairs |= {caption: figure for caption, figure in found.items() if caption not in pairs or gap(caption, figure) <= gap(caption, pairs[caption])}
    return pairs
