"""Test the architect game."""

import itertools as it

import numpy as np

from architect import (
    Cards, FloorPlan, is_achievable_areas, prob_achievable_areas, prod_unique)


def test_cards_initializes():
    cards = Cards()
    assert cards


def test_floor_plan_initializes():
    plan = FloorPlan()
    assert plan


def test_is_achievable_areas():
    areas = np.array([4, 6, 9])
    cards = np.array([2, 2, 3, 3])
    assert is_achievable_areas(areas, prod_unique(cards))
    areas = np.array([4, 6, 9])
    cards = np.array([2, 3, 3])
    assert not is_achievable_areas(areas, prod_unique(cards))
    cards = np.array([2, 3])
    assert not is_achievable_areas(areas, prod_unique(cards))
    areas = np.array([6])
    assert is_achievable_areas(areas, prod_unique(cards))


def test_prob_achievable_areas():
    areas = np.array([4, 6, 9])
    cards = np.array([2, 2, 3, 3])
    # combn = np.array(list(it.combinations(cards, 2)))
    # products = np.prod(combn, axis=1)
    expected = np.array([1/6, 2/3, 1/6])
    result = prob_achievable_areas(areas, cards)
    assert np.all(expected == result)
    cards = np.array([2, 3, 3])
    expected = np.array([0, 2/3, 1/3])
    result = prob_achievable_areas(areas, cards)
    assert np.all(expected == result)
