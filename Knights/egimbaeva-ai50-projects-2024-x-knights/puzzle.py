from logic import *

# ----- Propositional symbols for who is knight/knave -----
AKnight = Symbol("A is a Knight")
AKnave  = Symbol("A is a Knave")
BKnight = Symbol("B is a Knight")
BKnave  = Symbol("B is a Knave")
CKnight = Symbol("C is a Knight")
CKnave  = Symbol("C is a Knave")

# ---------------------------------------------------------
# Puzzle 0
# A says: "I am both a knight and a knave."
# Knights tell the truth; knaves lie.
knowledge0 = And(
    Or(AKnight, AKnave),
    Not(And(AKnight, AKnave)),

    # If A is a knight -> the sentence is true
    Implication(AKnight, And(AKnight, AKnave)),
    # If A is a knave  -> the sentence is false
    Implication(AKnave,  Not(And(AKnight, AKnave))),
)

# ---------------------------------------------------------
# Puzzle 1
# A says: "We are both knaves."
# B says nothing.
knowledge1 = And(
    # each is knight xor knave
    Or(AKnight, AKnave), Not(And(AKnight, AKnave)),
    Or(BKnight, BKnave), Not(And(BKnight, BKnave)),

    # A's statement content
    Implication(AKnight, And(AKnave, BKnave)),
    Implication(AKnave,  Not(And(AKnave, BKnave))),
)

# ---------------------------------------------------------
# Puzzle 2
# A says: "We are the same kind."
# B says: "We are of different kinds."
knowledge2 = And(
    Or(AKnight, AKnave), Not(And(AKnight, AKnave)),
    Or(BKnight, BKnave), Not(And(BKnight, BKnave)),

    # A's sentence: same kind ↔ AKnight ↔ BKnight
    Implication(AKnight, Biconditional(AKnight, BKnight)),
    Implication(AKnave,  Not(Biconditional(AKnight, BKnight))),

    # B's sentence: different kind
    Implication(BKnight, Not(Biconditional(AKnight, BKnight))),
    Implication(BKnave,  Biconditional(AKnight, BKnight)),
)

# ---------------------------------------------------------
# Puzzle 3
# A says either "I am a knight." or "I am a knave" (we don't know which).
# B says: "A said 'I am a knave'." and "C is a knave."
# C says: "A is a knight."

# Model *what A actually said* as separate propositions.
A_said_knight = Symbol("A said 'I am a Knight'")
A_said_knave  = Symbol("A said 'I am a Knave'")

knowledge3 = And(
    # xor constraints for roles
    Or(AKnight, AKnave), Not(And(AKnight, AKnave)),
    Or(BKnight, BKnave), Not(And(BKnight, BKnave)),
    Or(CKnight, CKnave), Not(And(CKnight, CKnave)),

    # A uttered exactly one of the two sentences
    Or(A_said_knight, A_said_knave),
    Not(And(A_said_knight, A_said_knave)),

    # If A is a knight, the sentence A uttered is true.
    # If A is a knave, the sentence A uttered is false.
    Implication(AKnight, Or(
        And(A_said_knight, AKnight),
        And(A_said_knave,  AKnave)
    )),
    Implication(AKnave, Or(
        And(A_said_knight, Not(AKnight)),
        And(A_said_knave,  Not(AKnave))
    )),

    # B makes TWO statements; as a knight both are true, as a knave both are false.
    Implication(BKnight, And(A_said_knave, CKnave)),
    Implication(BKnave,  And(Not(A_said_knave), Not(CKnave))),

    # C's single statement about A
    Implication(CKnight, AKnight),
    Implication(CKnave,  Not(AKnight)),
)

# ---------------------------------------------------------
# Run model checking on all puzzles
puzzles = [
    ("Puzzle 0", knowledge0),
    ("Puzzle 1", knowledge1),
    ("Puzzle 2", knowledge2),
    ("Puzzle 3", knowledge3),
]

for name, knowledge in puzzles:
    print(name)
    for symbol in [AKnight, AKnave, BKnight, BKnave, CKnight, CKnave]:
        if model_check(knowledge, symbol):
            print(f"    {symbol}")