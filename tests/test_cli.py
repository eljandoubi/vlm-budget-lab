from vlm_budget import cli
from vlm_budget import scene as sc


def test_cost_command_prints_the_hand_counted_numbers(capsys):
    assert cli.main(["cost", "--k", "8", "--d", "32"]) == 0
    out = capsys.readouterr().out
    assert "flops             696448" in out
    assert "activation bytes  48520" in out


def test_sample_command_prints_one_line_per_sample(capsys):
    assert cli.main(["sample", "--regime", "R2", "--n", "4"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 4
    for line in lines:
        question, answer = line.split(" -> ")
        assert question.endswith("?") and answer in sc.ANSWERS


def test_grid_command_lists_every_configuration(capsys):
    assert cli.main(["grid"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2 + 72
    assert lines[2].startswith("k=8 ") and lines[-1].endswith("1.0000")


def test_question_text_round_trip_for_every_question_of_a_scene():
    scene = sc.make_scene([(0, 0, 8, 8, 3), (1, 1, 24, 8, 4), (2, 2, 8, 24, 3)])
    for qtype, a1, a2, _ in sc.questions_of_scene(*scene.lists(0)):
        tokens = sc.encode_question(qtype, a1, a2)
        assert sc.decode_question(tokens) == (qtype, a1, a2)
        assert "{}" not in sc.question_text(tokens)
    assert (
        sc.question_text(sc.encode_question(sc.EXISTS, 2, 1)) == "is there a blue ring?"
    )
    assert sc.question_text(sc.encode_question(sc.LARGEST_COLOUR)) == (
        "what colour is the largest object?"
    )
