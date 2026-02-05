"""
Tic Tac Toe Player
"""

import math
import copy

X = "X"
O = "O"
EMPTY = None


def initial_state():
    """
    Returns starting state of the board.
    """
    return [[EMPTY, EMPTY, EMPTY],
            [EMPTY, EMPTY, EMPTY],
            [EMPTY, EMPTY, EMPTY]]


def player(board):
    """
    Returns player who has the next turn on a board.
    """
    x_count = 0
    o_count = 0
    
    for row in board:
        x_count += row.count(X)
        o_count += row.count(O)
    
    # X starts first, so if equal moves, it's X's turn
    return X if x_count <= o_count else O


def actions(board):
    """
    Returns set of all possible actions (i, j) available on the board.
    """
    possible_actions = set()
    
    for i in range(3):
        for j in range(3):
            if board[i][j] == EMPTY:
                possible_actions.add((i, j))
    
    return possible_actions


def result(board, action):
    """
    Returns the board that results from making move (i, j) on the board.
    """
    i, j = action
    
    # Check if action is valid
    if i < 0 or i > 2 or j < 0 or j > 2 or board[i][j] != EMPTY:
        raise Exception("Invalid action")
    
    # Create a deep copy of the board
    new_board = copy.deepcopy(board)
    
    # Get current player and make the move
    current_player = player(board)
    new_board[i][j] = current_player
    
    return new_board


def winner(board):
    """
    Returns the winner of the game, if there is one.
    """
    # Check rows
    for i in range(3):
        if board[i][0] == board[i][1] == board[i][2] and board[i][0] is not None:
            return board[i][0]
    
    # Check columns
    for j in range(3):
        if board[0][j] == board[1][j] == board[2][j] and board[0][j] is not None:
            return board[0][j]
    
    # Check diagonals
    if board[0][0] == board[1][1] == board[2][2] and board[0][0] is not None:
        return board[0][0]
    
    if board[0][2] == board[1][1] == board[2][0] and board[0][2] is not None:
        return board[0][2]
    
    return None


def terminal(board):
    """
    Returns True if game is over, False otherwise.
    """
    # Check if there's a winner
    if winner(board) is not None:
        return True
    
    # Check if board is full
    for row in board:
        if EMPTY in row:
            return False
    
    return True


def utility(board):
    """
    Returns 1 if X has won the game, -1 if O has won, 0 otherwise.
    """
    win = winner(board)
    
    if win == X:
        return 1
    elif win == O:
        return -1
    else:
        return 0


def minimax(board):
    """
    Returns the optimal action for the current player on the board.
    """
    if terminal(board):
        return None
    
    current_player = player(board)
    
    if current_player == X:
        _, action = max_value(board)
        return action
    else:
        _, action = min_value(board)
        return action


def max_value(board):
    """
    Helper function for minimax: returns the maximum utility value and corresponding action.
    """
    if terminal(board):
        return utility(board), None
    
    v = -math.inf
    best_action = None
    
    for action in actions(board):
        new_board = result(board, action)
        min_val, _ = min_value(new_board)
        
        if min_val > v:
            v = min_val
            best_action = action
            
            # Alpha-beta pruning optimization
            if v == 1:
                return v, best_action
    
    return v, best_action


def min_value(board):
    """
    Helper function for minimax: returns the minimum utility value and corresponding action.
    """
    if terminal(board):
        return utility(board), None
    
    v = math.inf
    best_action = None
    
    for action in actions(board):
        new_board = result(board, action)
        max_val, _ = max_value(new_board)
        
        if max_val < v:
            v = max_val
            best_action = action
            
            # Alpha-beta pruning optimization
            if v == -1:
                return v, best_action
    
    return v, best_action