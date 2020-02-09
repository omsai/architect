"""Test the architect game."""

from architect import Cards, FloorPlan


def test_cards_initializes():
    cards = Cards()
    assert cards


def test_floor_plan_initializes():
    plan = FloorPlan()
    assert plan
