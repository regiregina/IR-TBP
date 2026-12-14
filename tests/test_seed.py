from src.utils.seed import set_seed


def test_seed_repeatable():
    import random
    set_seed(7); a = [random.random() for _ in range(3)]
    set_seed(7); b = [random.random() for _ in range(3)]
    assert a == b
