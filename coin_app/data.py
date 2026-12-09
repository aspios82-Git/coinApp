import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGES_DIR = PROJECT_ROOT / "sample_images"
COIN_COLUMNS = ("file", "n_10", "n_50", "n_100", "n_500", "count", "total_won", "note")
DIFF_COLUMNS = ("pair", "n_diff", "boxes", "note")
COIN_VALUES = {"n_10": 10, "n_50": 50, "n_100": 100, "n_500": 500}


@dataclass(frozen=True)
class CoinAnswer:
    filename: str
    n_10: int
    n_50: int
    n_100: int
    n_500: int
    count: int
    total_won: int
    note: str


@dataclass(frozen=True)
class DifferenceBox:
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class DiffAnswer:
    pair: str
    n_diff: int
    boxes: Tuple[DifferenceBox, ...]
    note: str


@dataclass(frozen=True)
class DiffImages:
    pair: str
    image_a: Path
    image_b: Path


def _read_rows(path: Path, required_columns: Tuple[str, ...]) -> List[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError("{} has no CSV header.".format(path))

        missing_columns = set(required_columns) - set(reader.fieldnames)
        if missing_columns:
            names = ", ".join(sorted(missing_columns))
            raise ValueError("{} is missing required columns: {}.".format(path, names))

        rows = list(reader)

    if not rows:
        raise ValueError("{} contains no data rows.".format(path))
    return rows


def _text_value(row: dict, column: str, path: Path, line_number: int) -> str:
    value = row.get(column)
    if value is None:
        raise ValueError("{} line {} is missing a '{}' value.".format(path, line_number, column))
    return value.strip()


def _required_text(row: dict, column: str, path: Path, line_number: int) -> str:
    value = _text_value(row, column, path, line_number)
    if not value:
        raise ValueError("{} line {} has an empty '{}' value.".format(path, line_number, column))
    return value


def _nonnegative_int(value: str, column: str, path: Path, line_number: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "{} line {} has a non-integer '{}' value: {!r}.".format(
                path, line_number, column, value
            )
        ) from error

    if parsed < 0:
        raise ValueError(
            "{} line {} has a negative '{}' value: {}.".format(
                path, line_number, column, parsed
            )
        )
    return parsed


def _parse_boxes(value: str, path: Path, line_number: int) -> Tuple[DifferenceBox, ...]:
    if not value.strip():
        return ()

    boxes = []
    for box_text in value.split(";"):
        coordinates = box_text.split(",")
        if len(coordinates) != 4:
            raise ValueError(
                "{} line {} has an invalid box {!r}; expected x,y,w,h.".format(
                    path, line_number, box_text
                )
            )

        x, y, width, height = (
            _nonnegative_int(item.strip(), "boxes", path, line_number)
            for item in coordinates
        )
        if width == 0 or height == 0:
            raise ValueError(
                "{} line {} has a box with a zero width or height.".format(path, line_number)
            )
        boxes.append(DifferenceBox(x=x, y=y, w=width, h=height))

    return tuple(boxes)


def load_coin_answers(
    sample_images_dir: Path = SAMPLE_IMAGES_DIR,
) -> Dict[str, CoinAnswer]:
    path = sample_images_dir / "coins" / "answers.csv"
    rows = _read_rows(path, COIN_COLUMNS)
    answers = {}

    for line_number, row in enumerate(rows, start=2):
        filename = _required_text(row, "file", path, line_number)
        if filename in answers:
            raise ValueError("{} line {} repeats file {!r}.".format(path, line_number, filename))

        counts = {
            column: _nonnegative_int(row[column], column, path, line_number)
            for column in COIN_VALUES
        }
        count = _nonnegative_int(row["count"], "count", path, line_number)
        total_won = _nonnegative_int(row["total_won"], "total_won", path, line_number)

        expected_count = sum(counts.values())
        expected_total = sum(counts[column] * value for column, value in COIN_VALUES.items())
        if count != expected_count:
            raise ValueError(
                "{} line {} has count {}, but denomination counts sum to {}.".format(
                    path, line_number, count, expected_count
                )
            )
        if total_won != expected_total:
            raise ValueError(
                "{} line {} has total_won {}, but denomination counts total {}.".format(
                    path, line_number, total_won, expected_total
                )
            )

        answers[filename] = CoinAnswer(
            filename=filename,
            n_10=counts["n_10"],
            n_50=counts["n_50"],
            n_100=counts["n_100"],
            n_500=counts["n_500"],
            count=count,
            total_won=total_won,
            note=_text_value(row, "note", path, line_number),
        )

    return answers


def load_diff_answers(
    sample_images_dir: Path = SAMPLE_IMAGES_DIR,
) -> Dict[str, DiffAnswer]:
    path = sample_images_dir / "diff" / "answers.csv"
    rows = _read_rows(path, DIFF_COLUMNS)
    answers = {}

    for line_number, row in enumerate(rows, start=2):
        pair = _required_text(row, "pair", path, line_number)
        if pair in answers:
            raise ValueError("{} line {} repeats pair {!r}.".format(path, line_number, pair))

        n_diff = _nonnegative_int(row["n_diff"], "n_diff", path, line_number)
        boxes = _parse_boxes(_text_value(row, "boxes", path, line_number), path, line_number)
        if n_diff != len(boxes):
            raise ValueError(
                "{} line {} has n_diff {}, but contains {} boxes.".format(
                    path, line_number, n_diff, len(boxes)
                )
            )

        answers[pair] = DiffAnswer(
            pair=pair,
            n_diff=n_diff,
            boxes=boxes,
            note=_text_value(row, "note", path, line_number),
        )

    return answers


def list_coin_examples(
    sample_images_dir: Path = SAMPLE_IMAGES_DIR,
) -> Tuple[Path, ...]:
    coin_dir = sample_images_dir / "coins"
    examples = []
    for filename in load_coin_answers(sample_images_dir):
        image_path = coin_dir / filename
        if not image_path.is_file():
            raise FileNotFoundError("Coin example image does not exist: {}".format(image_path))
        examples.append(image_path)
    return tuple(examples)


def list_diff_pairs(
    sample_images_dir: Path = SAMPLE_IMAGES_DIR,
) -> Tuple[DiffImages, ...]:
    diff_dir = sample_images_dir / "diff"
    pairs = []
    for pair in load_diff_answers(sample_images_dir):
        image_a = diff_dir / "{}_a.png".format(pair)
        image_b = diff_dir / "{}_b.png".format(pair)
        for image_path in (image_a, image_b):
            if not image_path.is_file():
                raise FileNotFoundError("Difference example image does not exist: {}".format(image_path))
        pairs.append(DiffImages(pair=pair, image_a=image_a, image_b=image_b))
    return tuple(pairs)


def scale_box(
    box: DifferenceBox,
    source_size: Tuple[int, int],
    target_size: Tuple[int, int],
) -> DifferenceBox:
    source_width, source_height = source_size
    target_width, target_height = target_size
    if min(source_width, source_height, target_width, target_height) <= 0:
        raise ValueError("Source and target image dimensions must be positive.")

    scale_x = target_width / source_width
    scale_y = target_height / source_height
    x = round(box.x * scale_x)
    y = round(box.y * scale_y)
    right = round((box.x + box.w) * scale_x)
    bottom = round((box.y + box.h) * scale_y)
    return DifferenceBox(
        x=x,
        y=y,
        w=max(1, right - x),
        h=max(1, bottom - y),
    )
