import pytest

from omni_ingest.agent.layout import caption_pairs, reading_order
from omni_ingest.core.ocr import LayoutBlock

Printed = list[tuple[str, tuple[float, float, float, float]]]

SPLIT_AND_REJOIN: Printed = [
    ("text", (272, 768, 1153, 917)),
    ("image", (1180, 713, 1477, 1056)),
    ("text", (347, 968, 384, 1001)),
    ("image", (444, 1003, 1011, 1150)),
    ("text", (334, 1179, 1372, 1227)),
    ("text", (272, 1251, 1473, 1357)),
]
BOX_BESIDE_A_PICTURE: Printed = [
    ("title", (468, 1092, 1274, 1140)),
    ("image", (333, 1162, 826, 1541)),
    ("caption", (394, 1545, 775, 1589)),
    ("text", (356, 1602, 1266, 1689)),
    ("text", (867, 1155, 1391, 1600)),
    ("text", (1335, 1632, 1448, 1717)),
    ("text", (420, 1817, 1467, 1926)),
]
FOUR_PICTURES: Printed = [
    ("text", (188, 163, 1225, 373)),
    ("image", (716, 410, 1347, 826)),
    ("image", (199, 427, 696, 839)),
    ("caption", (325, 848, 648, 898)),
    ("caption", (907, 848, 1241, 898)),
    ("image", (193, 928, 772, 1347)),
    ("image", (824, 928, 1419, 1375)),
    ("caption", (368, 1371, 684, 1419)),
    ("caption", (1011, 1377, 1330, 1423)),
    ("caption", (514, 1427, 1095, 1475)),
    ("text", (188, 1506, 1225, 1715)),
]
SIX_OBJECTS: Printed = [
    ("text", (186, 346, 1225, 455)),
    ("image", (195, 497, 445, 708)),
    ("caption", (224, 721, 412, 763)),
    ("image", (490, 497, 742, 708)),
    ("caption", (565, 721, 671, 763)),
    ("image", (791, 497, 1040, 708)),
    ("caption", (887, 728, 943, 763)),
    ("image", (195, 824, 445, 1035)),
    ("caption", (242, 1057, 394, 1094)),
    ("image", (493, 824, 742, 1035)),
    ("caption", (534, 1053, 711, 1094)),
    ("image", (791, 824, 1040, 1035)),
    ("caption", (819, 1057, 1011, 1096)),
    ("text", (1082, 680, 1199, 713)),
    ("text", (1083, 721, 1283, 758)),
    ("text", (1085, 763, 1258, 804)),
    ("text", (1085, 813, 1212, 846)),
    ("text", (1085, 854, 1208, 891)),
    ("caption", (478, 1159, 933, 1207)),
    ("table", (199, 1238, 1215, 1608)),
    ("title", (190, 1663, 833, 1722)),
    ("text", (186, 1732, 1192, 1939)),
]
TWO_PICTURES: Printed = [
    ("list", (424, 253, 1462, 780)),
    ("image", (193, 804, 806, 1262)),
    ("image", (826, 804, 1449, 1262)),
    ("caption", (547, 1268, 1317, 1318)),
    ("list", (424, 1360, 1452, 1791)),
]
TIGHT_GRID: Printed = [
    ("text", (419, 318, 1457, 673)),
    ("image", (321, 702, 872, 1066)),
    ("image", (899, 702, 1452, 1066)),
    ("caption", (382, 1092, 811, 1133)),
    ("caption", (920, 1092, 1429, 1129)),
    ("image", (381, 1151, 816, 1501)),
    ("image", (951, 1170, 1395, 1467)),
    ("caption", (439, 1530, 755, 1567)),
    ("caption", (892, 1530, 1457, 1569)),
    ("image", (325, 1589, 869, 1902)),
    ("caption", (480, 1926, 714, 1966)),
    ("text", (902, 1595, 1448, 1953)),
]
TEXT_UNDER_PICTURES: Printed = [
    ("text", (267, 1013, 1474, 1124)),
    ("image", (312, 1155, 664, 1434)),
    ("text", (293, 1443, 648, 1591)),
    ("image", (684, 1155, 1037, 1434)),
    ("text", (689, 1443, 1035, 1586)),
    ("image", (1058, 1155, 1419, 1434)),
    ("text", (1063, 1443, 1431, 1541)),
    ("text", (267, 1630, 1474, 1793)),
]
SIDE_HEADER: Printed = [
    ("header", (140, 1434, 188, 1905)),
    ("text", (420, 163, 1461, 268)),
    ("text", (420, 272, 1461, 634)),
    ("image", (277, 649, 1452, 1310)),
    ("text", (417, 1329, 1461, 1430)),
]


def _blocks(printed: Printed) -> list[LayoutBlock]:
    return [LayoutBlock(type=kind, bbox=bbox) for kind, bbox in printed]


def test_a_figure_beside_a_paragraph_comes_before_the_next_figure():
    paragraph, rectangle, label, strip, example, question = range(6)
    ocr_order = _blocks(SPLIT_AND_REJOIN)

    assert reading_order(ocr_order) == [paragraph, rectangle, label, strip, example, question]

    late = [ocr_order[index] for index in (paragraph, label, strip, rectangle, example, question)]
    assert [late[index] for index in reading_order(late)] == ocr_order


def test_the_end_of_a_box_comes_after_its_start():
    title, picture, caption, end, start, bubble, after = range(7)

    assert reading_order(_blocks(BOX_BESIDE_A_PICTURE)) == [title, picture, caption, start, end, bubble, after]


def test_four_pictures_keep_their_own_captions():
    text, second, first, caption_1, caption_2, third, fourth, caption_3, caption_4, group, after = range(11)
    blocks = _blocks(FOUR_PICTURES)

    assert reading_order(blocks) == [text, first, caption_1, second, caption_2, third, caption_3, fourth, caption_4, group, after]
    assert caption_pairs(blocks) == {caption_1: first, caption_2: second, caption_3: third, caption_4: fourth}


def test_six_objects_stay_with_their_names():
    blocks = _blocks(SIX_OBJECTS)

    assert reading_order(blocks) == list(range(22))
    assert caption_pairs(blocks) == {2: 1, 4: 3, 6: 5, 8: 7, 10: 9, 12: 11, 18: 19}


def test_two_pictures_with_one_caption_keep_their_order():
    assert reading_order(_blocks(TWO_PICTURES)) == [0, 1, 2, 3, 4]


def test_a_tight_grid_keeps_each_caption_with_its_figure():
    text, roof, laterite, roof_caption, laterite_caption, axes, arrows, axes_caption, arrows_caption, quarry, quarry_caption, after = range(12)
    blocks = _blocks(TIGHT_GRID)

    assert reading_order(blocks) == [text, roof, roof_caption, laterite, laterite_caption, axes, axes_caption, arrows, arrows_caption, quarry, quarry_caption, after]
    assert caption_pairs(blocks) == {roof_caption: roof, laterite_caption: laterite, axes_caption: axes, arrows_caption: arrows, quarry_caption: quarry}


def test_text_under_a_figure_stays_with_it():
    assert reading_order(_blocks(TEXT_UNDER_PICTURES)) == list(range(8))


def test_a_header_beside_the_page_does_not_attract_a_figure():
    assert reading_order(_blocks(SIDE_HEADER)) == [0, 1, 2, 3, 4]


def test_columns_keep_the_ocr_order_right_to_left():
    printed: Printed = [("text", (320, 100, 550, 200)), ("text", (320, 220, 550, 700)), ("text", (50, 100, 280, 300)), ("text", (50, 320, 280, 700))]

    assert reading_order(_blocks(printed)) == [0, 1, 2, 3]


@pytest.mark.parametrize("first_column, second_column", [((50, 280), (320, 550)), ((320, 550), (50, 280))])
@pytest.mark.parametrize("picture_first", [True, False])
def test_a_picture_stays_in_its_column(first_column, second_column, picture_first):
    def box(column: tuple[int, int], top: int, bottom: int) -> tuple[float, float, float, float]:
        return (column[0], top, column[1], bottom)

    picture_column: Printed = [("text", box(second_column, 100, 200)), ("image", box(second_column, 220, 400)), ("text", box(second_column, 420, 700))]
    text_column: Printed = [("text", box(first_column, 100, 300)), ("text", box(first_column, 350, 500)), ("text", box(first_column, 520, 700))]
    printed = picture_column + text_column if picture_first else text_column + picture_column

    assert reading_order(_blocks(printed)) == list(range(6))


@pytest.mark.parametrize("first_column, second_column", [((50, 280), (320, 550)), ((320, 550), (50, 280))])
def test_a_picture_at_the_top_of_the_second_column_stays_there(first_column, second_column):
    (left, right), (picture_left, picture_right) = first_column, second_column
    printed: Printed = [
        ("title", (50, 50, 550, 80)),
        ("text", (left, 100, right, 300)),
        ("text", (left, 320, right, 700)),
        ("image", (picture_left, 100, picture_right, 280)),
        ("text", (picture_left, 300, picture_right, 700)),
    ]

    assert reading_order(_blocks(printed)) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("captions_first", [True, False])
def test_captions_above_and_below_a_column_of_figures_pair_on_one_side(captions_first):
    kinds = ["caption", "image"] if captions_first else ["image", "caption"]
    heights = {"caption": 20, "image": 100}
    printed: Printed = []
    top = 0
    for kind in kinds * 3:
        printed.append((kind, (50, top, 300, top + heights[kind])))
        top += heights[kind] + 5

    pairs = caption_pairs(_blocks(printed))

    assert pairs == ({0: 1, 2: 3, 4: 5} if captions_first else {1: 0, 3: 2, 5: 4})


def test_two_flat_blocks_on_one_line_do_not_stop_the_order():
    assert reading_order(_blocks([("text", (0, 10, 50, 10)), ("text", (0, 10, 50, 10))])) == [0, 1]


def test_a_picture_follows_the_label_printed_in_it():
    blocks = _blocks([
        ("text", (86, 404, 100, 417)),
        ("text", (337, 404, 351, 417)),
        ("image", (303, 443, 376, 531)),
        ("text", (86, 566, 100, 580)),
        ("text", (329, 566, 347, 582)),
        ("text", (448, 565, 467, 580)),
        ("image", (73, 388, 117, 531)),
        ("image", (319, 543, 361, 685)),
    ])

    assert reading_order(blocks) == [0, 6, 1, 2, 3, 4, 7, 5]


def test_a_picture_around_several_texts_stays_in_its_place():
    blocks = _blocks([("image", (50, 100, 400, 500)), ("text", (60, 120, 390, 200)), ("text", (60, 220, 390, 300))])

    assert reading_order(blocks) == [0, 1, 2]


def test_a_picture_that_was_added_last_does_not_push_the_text_below_it_down():
    blocks = _blocks([("text", (373, 164, 494, 242)), ("title", (65, 307, 183, 328)), ("text", (65, 332, 497, 370)), ("image", (369, 122, 437, 164))])

    assert reading_order(blocks) == [3, 0, 1, 2]


def test_a_caption_between_a_picture_and_a_table_goes_with_the_nearer_one():
    printed: Printed = [
        ("image", (100, 100, 400, 300)),
        ("caption", (100, 330, 400, 350)),
        ("table", (100, 355, 400, 500)),
        ("image", (500, 100, 800, 300)),
        ("caption", (500, 305, 800, 325)),
        ("table", (500, 355, 800, 500)),
    ]

    assert caption_pairs(_blocks(printed)) == {1: 2, 4: 3}
