"""Test the architect game."""

import numpy as np
import pytest

from architect import (
    DTYPE, Game, Player, discard_from_beginning, is_achievable_areas, pairs,
    prob_achievable_areas, products)
# pylint: disable=missing-function-docstring


def test_player_initializes():
    player = Player(lambda: None)
    assert player


def test_player_draw_exceeding_hand_limit_raises_error():
    player = Player(lambda: None)
    player.hand = np.arange(1, Player.MAX_HAND + 2)
    with pytest.raises(BufferError, match='hand'):
        player.draw(np.array([Player.MAX_HAND + 2]))


def test_player_draw_discards_from_hand():
    player = Player(discard_from_beginning)
    player.hand = np.arange(1, Player.MAX_HAND + 1)
    assert player.hand.size == Player.MAX_HAND
    player.draw(np.array([Player.MAX_HAND + 1]))
    assert player.hand.size == Player.MAX_HAND


def test_discard_from_beginning():
    hand = np.arange(1, 11)
    assert np.all(discard_from_beginning(hand, 1) == np.arange(2, 11))
    assert np.all(discard_from_beginning(hand, 3) == np.arange(4, 11))


def test_game_initializes():
    game = Game()
    assert game


def test_game_draw_from_empty_deck_raises_error():
    game = Game()
    game.deck = np.array([])
    with pytest.raises(BufferError, match='deck'):
        game.draw()


def test_game_draw_fetches_multiple_cards():
    game = Game()
    assert game.player.hand.size
    game.player.hand = np.array([], dtype=DTYPE)
    assert not game.player.hand.size
    game.draw(3)
    assert game.player.hand.size == 3


def test_game_build_owned_room_raises_error():
    game = Game()
    assert np.all(game.room_owner == 0)
    game.build_room(0)
    game.build_room(3)
    game.build_room(5)
    with pytest.raises(ValueError, match='room'):
        game.build_room(0)


def test_game_build_room_after_game_over_raises_error():
    game = Game()
    assert np.all(game.room_owner == 0)
    for room in range(game.rooms_majority):
        game.build_room(room)
    with pytest.raises(ValueError, match='over'):
        game.build_room(room + 1)


def test_pairs():
    cards = np.array([2, 2, 3, 3])
    expected = np.array(
        [[2, 2],
         [2, 3],
         [3, 3]])
    result = pairs(cards)
    assert np.all(expected == result)


def test_products():
    cards = np.array([2, 2, 3, 3])
    expected = np.array([4, 6, 9])
    result = products(cards)
    assert np.all(expected == result)


def test_is_achievable_areas():
    areas = np.array([4, 6, 9])
    cards = np.array([2, 2, 3, 3])
    assert is_achievable_areas(areas, products(cards))
    areas = np.array([4, 6, 9])
    cards = np.array([2, 3, 3])
    assert not is_achievable_areas(areas, products(cards))
    cards = np.array([2, 3])
    assert not is_achievable_areas(areas, products(cards))
    areas = np.array([6])
    assert is_achievable_areas(areas, products(cards))


def test_prob_achievable_areas():
    areas = np.array([4, 6, 9])
    cards = np.array([2, 2, 3, 3])
    expected = np.array([1/6, 2/3, 1/6])
    result = prob_achievable_areas(areas, cards)
    assert np.all(expected == result)
    cards = np.array([2, 3, 3])
    expected = np.array([0, 2/3, 1/3])
    result = prob_achievable_areas(areas, cards)
    assert np.all(expected == result)
