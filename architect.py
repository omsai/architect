"""The Architect game: combinatorial game theory and balance simulations.

The Architect game is a 1v1 competitive game, where the 2 players each hold up
to 4 numbers cards and have a common floor plan of rooms with known areas.  The
goal for a player is to spend 2 or more cards at a time to obtain an exact area
solution for a room, until all of the rooms are built.  At first, players must
multiply the numbers on any 2 of their cards together to get the area of a
room.  As the game progresses they have additional modifiers to add or subtract
one card from another before multiplying with a third card.  A round ends when
all the rooms of the floor plan are built, and the player with the highest
number of rooms wins; the number of rooms must be odd so that ties are not
possible; if there are 7 rooms, the first player to build 4 rooms wins.

The design goals are to:

1) Ensure the game always winnable: by shuffling the deck millions of times.
2) Balance fairness: player1 and player2 should win as equally as possible.
3) Maximize fun by:
   a) Minimizing the number of times each player has to draw (which makes the
      game run longer).
   b) Optimizing the number of calculations possible to play a turn to around 6
      (so that there is some calculation, but it's not tedious for the player).
   c) Having combinatorial entropy from the modifier cards and otherwise low
      cards (so that the probability of winning changes dramatically from a
      card draw) and a strategy of holding onto certain cards pays out.

Modifiers that are unlocked are addition and subtraction.  Upon building their
first room, the player unlocks addition; the first time addition is unlocked in
the game, the other player draws an extra card.  Then upon building their
second room, the player gets subtraction; the first time subtraction is
unlocked in the game, the other player draws an extra card.

"""

import itertools as it
from collections import Counter

import numpy as np


def is_valid_cards(cards, min_num, max_num):
    return min_num <= np.min(cards) <= np.max(cards) <= max_num


class Cards():
    """Integer number cards distributed among the deck, player1 and player2."""
    def __init__(self, seed=123):
        min_num = 1
        max_num = 10
        n_repeats = 4
        cards = np.repeat(np.arange(min_num, max_num + 1), n_repeats)
        assert is_valid_cards(cards, min_num, max_num)
        self.cards = cards
        self.deck = self.cards.copy()
        np.random.seed(seed)
        np.random.shuffle(self.deck)
        # Draw cards from the deck and distribute among the 2 players.
        self.player1 = self.deck[:2]
        assert self.player1.size == 2
        self.player2 = self.deck[2:5]
        assert self.player2.size == 3
        self.deck = self.deck[5:]
        assert self.is_valid_distrib()

    def is_valid_distrib(self):
        if self.cards.size != (
                self.deck.size + self.player1.size + self.player2.size):
            return False
        cards = np.hstack((self.player1, self.player2, self.deck))
        if not np.all(self.cards == np.sort(cards)):
            return False
        return True

    def draw(self, player):
        if self.deck.size == 0:
            raise ValueError('Empty deck!  Cannot draw cards!')
        if player == 1:
            if self.player1.size > 4:
                raise ValueError('Player 1 already has 4 cards!  Cannot draw!')
            self.player1 = np.append(self.player1, self.deck[0])
            self.deck = self.deck[1:]
        elif player == 2:
            if self.player2.size > 4:
                raise ValueError('Player 2 already has 4 cards!  Cannot draw!')
            self.player2 = np.append(self.player2, self.deck[0])
            self.deck = self.deck[1:]
        else:
            raise ValueError('Player choice must be 1 or 2!')


def is_valid_areas(areas):
    n = areas.size
    for i in range(1, int(np.floor(n / 2))):
        draw = [np.array(draw) for draw in it.combinations(areas, i)]
        complement = [np.setdiff1d(areas, combn) for combn in draw]
        draw_sums = np.sum(np.array(draw), axis=1)
        complement_sums = np.sum(np.array(complement), axis=1)
        if not np.all(draw_sums != complement_sums):
            return False
    return True


def is_achievable_areas(areas, products_unique):
    not_achievable = np.setdiff1d(areas, products_unique, assume_unique=True)
    # import pdb; pdb.set_trace()
    return not_achievable.size == 0


def prod_unique(arr, choose=2):
    pairs = it.combinations(arr, choose)
    products = np.array([a * b for a, b in pairs])
    return np.unique(products)


def prob_achievable_areas(areas, cards):
    """Ignore discarding cards for now."""
    pairs = it.combinations(cards, 2)
    products = np.array([a * b for a, b in pairs])
    counts = Counter(products)
    counts_areas = np.array([counts[area] for area in areas])
    return counts_areas / products.size


class FloorPlan():
    def __init__(self, max_area=200):
        # To guarantee there are no ties for sums of rooms, we need to generate
        # a set of subset distinct sum integers.  A nice side effect is that
        # the numbers will usually be even because they are based on powers of
        # 2: https://stackoverflow.com/a/26103193
        p = int(np.floor(np.log2(max_area)))
        n_rooms = p - 1
        self.areas = np.array([2**i + 2**(p - 1) for i in range(1, p - 1)])
        assert is_valid_areas(self.areas)
        self.owner = np.zeros(n_rooms)
