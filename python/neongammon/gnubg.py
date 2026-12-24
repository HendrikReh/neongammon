# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""
Interface to GNUbg CLI for position evaluation.

Provides:
  - GnuBgAnalyzer class (same interface as BgBotAnalyzer):
      cube_action()        — cubeful ND/DT/DP equities + cubeless probs
      post_move_analytics() — cubeless probs + cubeful equity
      checker_play()       — ranked legal moves with equities and probs
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import weakref

from . import settings
from ._primitives import (
    _normalize_cube_context,
    _validate_analysis_board,
    _validate_dice,
    flip_board as _flip_board,
    flip_owner as _flip_cube_owner,
    invert_probs,
    resolve_owner as _resolve_owner_name,
)
from .types import (
    CheckerPlayResult,
    CubeActionResult,
    MoveAnalysis,
    PostMoveAnalysis,
    Probabilities,
)


GNUBG_PLIES_BY_LEVEL = {'1ply': 0, '2ply': 1, '3ply': 2, '4ply': 3}
_EVAL_LEVELS = GNUBG_PLIES_BY_LEVEL


def resolve_gnubg_cli(executable=None):
    """Find an independently installed GNU Backgammon command-line program."""
    requested = executable or os.environ.get('GNUBG_CLI')
    if requested:
        path = shutil.which(requested)
        if path:
            return str(Path(path).resolve())
        raise FileNotFoundError(f"GNUbg executable not found: {requested}")

    candidates = (settings.gnubg_path(), 'gnubg', '/opt/homebrew/bin/gnubg', '/usr/local/bin/gnubg')
    for name in candidates:
        if not name:
            continue
        path = shutil.which(name)
        if path:
            return str(Path(path).resolve())
    raise FileNotFoundError("GNU Backgammon CLI not found. Set GNUBG_CLI or pass --gnubg-cli.")


def gnubg_version(executable):
    result = subprocess.run(
        [executable, '--version'],
        capture_output=True, encoding='utf-8', errors='replace', timeout=15,
    )
    version = re.search(r'^GNU Backgammon \S.*$', result.stdout, re.MULTILINE)
    if result.returncode != 0 or not version:
        raise ValueError(f"Could not identify the GNU Backgammon CLI at {executable}")
    return version.group().strip()


_BEST_HINT = re.compile(r'^\s*1\.\s+Cube(?:ful|less)\s+\d+-ply\s+(.+?)\s+Eq\.:', re.MULTILINE)
_CUBE_HINT = re.compile(
    r'^Proper cube action: (no |too good to |optional )?(?:re)?double, (take|pass)\b',
    re.MULTILINE | re.IGNORECASE,
)
_MOVE_CHAIN = re.compile(r'(bar|[1-9]\d?)((?:/(?:off|[1-9]\d?\*?))+)(?:\(([2-4])\))?')


def _hint_board(board, move):
    """Map GNUbg's move notation to an endpoint in the mover's perspective."""
    result = list(board)
    hits = set()
    for token in move.split():
        chain = _MOVE_CHAIN.fullmatch(token)
        if not chain:
            raise ValueError(f"Unrecognized GNUbg checker move: {move!r}")
        origin, path, count = chain.groups()
        source = 25 if origin == 'bar' else int(origin)
        steps = path[1:].split('/')
        destination = steps[-1].rstrip('*')
        if (not 1 <= source <= 25 or any(step.rstrip('*') == 'off' for step in steps[:-1])
                or any(not 1 <= int(step.rstrip('*')) <= 24 for step in steps if step != 'off')):
            raise ValueError(f"Invalid points in GNUbg checker move: {move!r}")
        number = int(count or 1)
        result[source] -= number
        if destination != 'off':
            result[int(destination)] += number
        hits.update(int(step[:-1]) for step in steps if step.endswith('*'))
    for point in hits:
        if board[point] != -1:
            raise ValueError(f"GNUbg reported a hit on a point without a blot: {move!r}")
        result[point] += 1
        result[0] += 1
    return result


class GnuBgPolicy:
    """Choose plays using an external GNUbg CLI and its own hints."""

    def __init__(self, eval_level, executable=None, *, timeout=120):
        if eval_level not in GNUBG_PLIES_BY_LEVEL:
            raise ValueError("GNUbg requires an evaluation level from 1P to 4P")
        self.native_plies = GNUBG_PLIES_BY_LEVEL[eval_level]
        self.executable = resolve_gnubg_cli(executable)
        self.timeout = timeout
        self._session = None

    def _hint(self, board, cube_value, cube_owner, dice=(0, 0), *, away1=0, away2=0,
              is_crawford=False, jacoby=True, beaver=False, max_cube_value=0):
        one_point = (away1, away2, is_crawford) == (1, 1, True)
        if beaver or ((away1 or away2 or is_crawford) and not one_point):
            raise ValueError("GNUbg head-to-head supports unlimited games without beavers and one-point matches")
        if one_point and (cube_value != 1 or cube_owner != 'centered' or dice == (0, 0)):
            raise ValueError("GNUbg one-point matches require checker play at a centered cube of 1")
        command = [
            'set player 0 human', 'set player 1 human', 'set seed 2',
            'set automatic roll off', 'set automatic move off', 'set automatic bearoff off',
            'set automatic doubles 0', 'set output rawboard on',
            # A new session copies the rules, and a running one ignores "set jacoby on".
            'set cube use on', 'set beavers 0', f'set jacoby {"on" if jacoby and not one_point else "off"}',
            'new match 1' if one_point else 'new session',
            'set evaluation sameasanalysis off',
        ]
        for kind in ('chequerplay', 'cubedecision'):
            command.extend((f'set evaluation {kind} eval plies {self.native_plies}',
                            f'set evaluation {kind} eval cubeful on',
                            f'set evaluation {kind} eval noise 0'))
        command.extend(('set turn 1', f'set board simple {_board_simple_str(board)}'))
        if not one_point:
            if max_cube_value and cube_value >= max_cube_value:
                command.extend(('set cube use off', 'set jacoby off'))
                cube_value, cube_owner = 1, 'centered'
            else:
                command.append(f'set cube value {cube_value}')
                if cube_owner != 'centered':
                    command.append(f'set cube owner {1 if cube_owner == "player" else 0}')
        if dice != (0, 0):
            command.append(f'set dice {dice[0]} {dice[1]}')
        command.extend(('show board', 'hint 1' if dice != (0, 0) else 'hint'))
        if self._session is None or self._session.process.poll() is not None:
            self._session = _GnuBgSession(self.executable, self.timeout)
        output = self._session.run('\n'.join(command), self.timeout)
        echo = next((line for line in reversed(output.splitlines()) if line.startswith('board:')), None)
        if echo is None:
            raise ValueError(f"GNUbg did not return a board for the requested position:\n{output}")
        fields = echo.split(':')
        try:
            match_length, score1, score2 = map(int, fields[3:6])
            points = list(map(int, fields[6:32]))
            turn, die1, die2, _, _, value, can_double, opp_can_double = map(int, fields[32:40])
        except ValueError as exc:
            raise ValueError(f"GNUbg returned an invalid board record: {echo}") from exc
        points[0] = -points[0]
        owners = {'centered': (1, 1), 'player': (1, 0), 'opponent': (0, 1)}
        if ((match_length, score1, score2) != (int(one_point), 0, 0)
                or points != list(board) or turn != 1 or sorted((die1, die2)) != sorted(dice)
                or value != cube_value or (can_double, opp_can_double) != owners[cube_owner]):
            raise ValueError(f"GNUbg did not accept the requested match, board, turn, dice or cube: {echo}")
        return output

    def checker_play(self, board, die1, die2, cube_value=1, cube_owner='centered', **rules):
        from .board import possible_moves

        legal = possible_moves(board, die1, die2)
        if len(legal) == 1:
            chosen = legal[0]
        else:
            output = self._hint(board, cube_value, cube_owner, (die1, die2), **rules)
            match = _BEST_HINT.search(output)
            if not match:
                raise ValueError(f"GNUbg did not recommend a checker move:\n{output}")
            chosen = _hint_board(board, match.group(1))
            if chosen not in legal:
                raise ValueError(f"GNUbg recommended an illegal checker move: {match.group(1)!r}")
        return SimpleNamespace(moves=[SimpleNamespace(board=chosen)])

    def cube_action(self, board, cube_value=1, cube_owner='centered', **rules):
        output = self._hint(board, cube_value, cube_owner, **rules)
        match = _CUBE_HINT.search(output)
        if not match:
            raise ValueError(f"GNUbg did not recommend a cube action:\n{output}")
        qualifier, response = match.groups()
        return SimpleNamespace(should_double=qualifier is None, should_take=response.lower() == 'take')


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def _run_gnubg(cmd, timeout=60, gnubg_path=None):
    """Run the GNUbg CLI with the given command and return stdout.

    ``gnubg_path`` overrides the binary; by default it is resolved by
    :func:`neongammon.settings.gnubg_path` on every call.
    """
    exe = gnubg_path or settings.gnubg_path()
    with tempfile.TemporaryDirectory(prefix='neongammon_gnubg_') as tmpdir:
        cmd_file = os.path.join(tmpdir, 'cmd.txt')
        with open(cmd_file, 'w', encoding='utf-8') as f:
            f.write(cmd)
        env = dict(os.environ)
        env['HOME'] = tmpdir
        result = subprocess.run(
            [exe, '-q', '-t', '--no-rc', '-c', cmd_file],
            capture_output=True, text=True, timeout=timeout, env=env,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"gnubg failed (rc={result.returncode}):\n"
                f"stderr: {result.stderr}\nstdout: {result.stdout}\n"
                f"command:\n{cmd}")
        return result.stdout


def _stop(process):
    process.kill()
    process.communicate()


class _GnuBgSession:
    """One GNUbg process that answers many command scripts, so only the first one pays for the start.

    Its evaluation cache is cleared before each script, so an answer does not depend on earlier ones.
    A script must set every option it relies on: options stay set for the next script.
    """

    _END = 'neongammon_end'

    def __init__(self, executable, timeout):
        self._lock = threading.Lock()
        # GNUbg needs its home folder only while it starts.
        with tempfile.TemporaryDirectory(prefix='neongammon_gnubg_') as home:
            self.process = subprocess.Popen(
                [executable, '-q', '-t', '--no-rc'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, env={**os.environ, 'HOME': home})
            weakref.finalize(self, _stop, self.process)
            self.run('', timeout)

    def run(self, cmd, timeout):
        """Return the output of ``cmd``. A failure ends the process."""
        stdin, stdout = self.process.stdin, self.process.stdout
        assert stdin is not None and stdout is not None
        lines = []
        with self._lock:
            timer = threading.Timer(timeout, self.process.kill)
            timer.start()
            try:
                # GNUbg answers the unknown help topic with a line that names it.
                stdin.write(f'clear cache\n{cmd}\nhelp {self._END}\n')
                stdin.flush()
                for line in stdout:
                    if self._END in line:
                        return ''.join(lines)
                    lines.append(line)
            except BrokenPipeError:
                pass
            except BaseException:
                self.process.kill()
                raise
            finally:
                timer.cancel()
            self.process.wait()
        raise RuntimeError(f"gnubg stopped or did not answer within {timeout} seconds:\n"
                           f"{''.join(lines)}\ncommand:\n{cmd}")


def _board_simple_str(checkers):
    """Format a board as 'set board simple ...' argument string."""
    parts = [str(checkers[25])]
    for n in checkers[1:25]:
        parts.append(str(n))
    parts.append(str(checkers[0]))
    return ' '.join(parts)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _parse_cube_section_full(lines):
    """Parse a single 'Cube analysis' section including cubeful equities.

    Args:
        lines: list of strings starting from the 'Cube analysis' header line.

    Returns:
        dict with cubeless probs/equity + cubeful ND/DT/DP + action info.
    """
    if len(lines) < 3:
        raise ValueError(f"Truncated cube analysis section: {lines!r}")
    # Line 0: "Cube analysis"
    # Line 1: "N-ply cubeless equity +X.XXX" or "+X.XXX (Money: +Y.YYY)" in match play
    eq_line = lines[1].strip()
    eq_match = re.search(r'equity\s+([+-]?\d+\.\d+)', eq_line)
    if eq_match is None:
        raise ValueError(f"Could not parse cubeless equity line: {eq_line!r}")
    eq_cubeless = float(eq_match.group(1))

    # Line 2: "  0.527 0.148 0.008 - 0.473 0.128 0.005"
    prob_line = lines[2].strip()
    bits = prob_line.split()
    if len(bits) < 7:
        raise ValueError(f"Truncated cube probability line: {prob_line!r}")
    p_win = float(bits[0])
    p_gw = float(bits[1])
    p_bw = float(bits[2])
    p_gl = float(bits[5])
    p_bl = float(bits[6])

    # Parse cubeful equities from numbered lines:
    # "1. No double           +0.465"
    # "2. Double, pass        +1.000  (+0.535)"
    # "3. Double, take        +0.394  (-0.071)"
    nd = dt = dp = None
    is_beaver = False
    optimal_action = ""
    for line in lines[3:]:
        line = line.strip()
        m = re.match(r'^\d+\.\s+(.+?)\s+([+-]?\d+\.\d+)', line)
        if m:
            act_name = m.group(1).strip()
            val = float(m.group(2))
            if ('No double' in act_name or 'No dbl' in act_name
                    or 'No redouble' in act_name):
                nd = val
            elif ('Double, take' in act_name or 'Redouble, take' in act_name
                    or 'Double, beaver' in act_name or 'Redouble, beaver' in act_name):
                dt = val
                if 'beaver' in act_name.lower():
                    is_beaver = True
            elif 'Double, pass' in act_name or 'Redouble, pass' in act_name:
                dp = val
        elif 'Proper cube action' in line:
            if ':' in line:
                optimal_action = line.split(':', 1)[1].strip()
                if 'beaver' in optimal_action.lower():
                    is_beaver = True
            break

    return {
        'p_win': p_win,
        'p_gw': p_gw,
        'p_bw': p_bw,
        'p_gl': p_gl,
        'p_bl': p_bl,
        'equity_cubeless': eq_cubeless,
        'equity_nd': nd,
        'equity_dt': dt,
        'equity_dp': dp,
        'optimal_action': optimal_action,
        'is_beaver': is_beaver,
    }


_EVAL_ROW_RE = re.compile(
    r'^\s*(static|(\d+)\s*-?\s*ply):\s+'
    r'(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+'
    r'([+-]?\d+\.\d+)(?:\s+([+-]?\d+\.\d+))?'
)

_EVAL_BLOCK_SPLIT_RE = re.compile(r'^Evaluator:\s*', re.MULTILINE)


def _parse_eval_section(section, n_plies=0):
    """Parse a single GNUbg ``eval`` output section.

    GNUbg's ``eval`` command always emits a ply evaluation table::

                Win     W(g)    W(bg)   L(g)    L(bg)   Equity    Cubeful
        static: 0.253   0.000   0.000   0.000   0.000   -0.494    -0.793
         1 ply: 0.255   0.000   0.000   0.000   0.000   -0.491    -0.816

    regardless of cube ownership, Crawford, DMP, or dead-cube status.  When
    the player on roll is allowed to double, ``eval`` also appends a
    ``Cube analysis`` block with ND/DT/DP equities.

    Returns:
        dict with keys: p_win, p_gw, p_bw, p_gl, p_bl, equity_cubeless,
        equity_nd, equity_dt, equity_dp, optimal_equity, optimal_action,
        can_double.
    """
    cube_idx = section.find('Cube analysis')
    table_part = section[:cube_idx] if cube_idx != -1 else section

    rows_by_ply = {}
    last_row = None
    for line in table_part.split('\n'):
        m = _EVAL_ROW_RE.match(line)
        if not m:
            continue
        ply = 0 if m.group(1) == 'static' else int(m.group(2))
        eq_cl = float(m.group(8))
        eq_cf = float(m.group(9)) if m.group(9) is not None else eq_cl
        row = {
            'p_win': float(m.group(3)),
            'p_gw': float(m.group(4)),
            'p_bw': float(m.group(5)),
            'p_gl': float(m.group(6)),
            'p_bl': float(m.group(7)),
            'equity_cubeless': eq_cl,
            'equity_cubeful': eq_cf,
        }
        rows_by_ply[ply] = row
        last_row = row

    if last_row is None:
        raise ValueError(f"No eval table row found in gnubg output:\n{section}")

    chosen = rows_by_ply.get(n_plies, last_row)
    nd = chosen['equity_cubeful']
    dt = None
    dp = None
    optimal_action = ""
    can_double = False
    is_beaver = False
    optimal_equity = nd

    if cube_idx != -1:
        cube = _parse_cube_section_full(section[cube_idx:].split('\n'))
        if cube['equity_nd'] is not None:
            nd = cube['equity_nd']
        dt = cube['equity_dt']
        dp = cube['equity_dp']
        optimal_action = cube['optimal_action']
        is_beaver = bool(cube.get('is_beaver', False))
        if dt is not None and dp is not None:
            can_double = True
            should_double = min(dt, dp) > nd
            should_take = dt <= dp
            optimal_equity = (dt if should_take else dp) if should_double else nd
        else:
            optimal_equity = nd

    return {
        'p_win': chosen['p_win'],
        'p_gw': chosen['p_gw'],
        'p_bw': chosen['p_bw'],
        'p_gl': chosen['p_gl'],
        'p_bl': chosen['p_bl'],
        'equity_cubeless': chosen['equity_cubeless'],
        'equity_nd': nd,
        'equity_dt': dt,
        'equity_dp': dp,
        'optimal_equity': optimal_equity,
        'optimal_action': optimal_action,
        'can_double': can_double,
        'is_beaver': is_beaver,
    }


def _parse_eval_batch(output, n_plies=0):
    """Parse all ``eval`` sections from a GNUbg stdout string."""
    parts = _EVAL_BLOCK_SPLIT_RE.split(output)
    if len(parts) > 1:
        return [_parse_eval_section(blk, n_plies=n_plies) for blk in parts[1:]]
    if _EVAL_ROW_RE.search(output):
        return [_parse_eval_section(output, n_plies=n_plies)]
    return []


def _parse_eval_single(output, n_plies=0):
    """Parse a single ``eval`` section from a GNUbg stdout string."""
    results = _parse_eval_batch(output, n_plies=n_plies)
    if not results:
        raise ValueError(f"No evaluation found in gnubg output:\n{output}")
    return results[-1]


# ---------------------------------------------------------------------------
# GnuBgAnalyzer class
# ---------------------------------------------------------------------------

def _match_dp_equity(away1: int, away2: int, cube_value: int, is_crawford: bool) -> float:
    """Compute MET-accurate Double/Pass EMG equity when ``can_double`` is False."""
    if away1 == 0 and away2 == 0:
        return 1.0
    try:
        from ._native import load_native
        bgbot_cpp = load_native()
        dp_mwc = bgbot_cpp._get_met_after(away1, away2, cube_value, True, is_crawford)
        return float(bgbot_cpp.mwc2eq(dp_mwc, away1, away2, cube_value, is_crawford))
    except ImportError:
        return 1.0


class GnuBgAnalyzer:
    """GNUbg-backed analyzer with the same interface as BgBotAnalyzer.

    Usage::

        from neongammon import GnuBgAnalyzer
        analyzer = GnuBgAnalyzer(eval_level="3ply")
        cube = analyzer.cube_action(board, cube_value=1, cube_owner="centered")
        print(cube.equity_nd, cube.equity_dt, cube.optimal_action)
    """

    def __init__(self, eval_level="1ply", timeout=120, jacoby=True, gnubg_path=None):
        """``gnubg_path``: the GNUbg binary for this analyzer; ``None`` uses
        :func:`neongammon.settings.gnubg_path` (code setting, ``NEONGAMMON_GNUBG``,
        the user settings file, then auto-detection)."""
        self.gnubg_path = os.fspath(gnubg_path) if gnubg_path is not None else None
        if eval_level not in _EVAL_LEVELS:
            raise ValueError(
                f"eval_level must be one of {list(_EVAL_LEVELS)}, got {eval_level!r}")
        self.n_plies = _EVAL_LEVELS[eval_level]
        # Display label uses our XG convention (1-ply = raw NN)
        self.eval_level_str = f"{self.n_plies + 1}-ply"
        self.timeout = timeout
        self.jacoby = jacoby

    # -- cube_action --------------------------------------------------------

    def cube_action(self, board, cube_value=1, cube_owner="centered",
                    *, away1=0, away2=0, is_crawford=False, jacoby=None):
        """Evaluate cube decision for a pre-roll position.

        Returns CubeActionResult with cubeful ND/DT/DP equities and cubeless
        probabilities, all from the current player's perspective.  When the
        player on roll cannot double (opponent owns the cube, Crawford game,
        DMP, or dead cube), returns ``should_double=False``,
        ``optimal_action="No Double"``, and ``equity_nd == optimal_equity``
        from GNUbg's ``eval`` output without crashing.

        Args:
            jacoby: Override the instance default. None = use self.jacoby.
                Auto-disabled for match play.
        """
        board = _validate_analysis_board(board)

        j, _ = _normalize_cube_context(
            cube_value, away1, away2, self.jacoby if jacoby is None else jacoby, False,
            cube_owner=cube_owner, is_crawford=is_crawford,
        )
        cmd = self._build_preroll_command(board, cube_value, cube_owner,
                                          away1=away1, away2=away2,
                                          is_crawford=is_crawford, jacoby=j)
        output = _run_gnubg(cmd, timeout=self.timeout, gnubg_path=self.gnubg_path)
        r = _parse_eval_single(output, n_plies=self.n_plies)

        probs = Probabilities(r['p_win'], r['p_gw'], r['p_bw'],
                              r['p_gl'], r['p_bl'])

        nd = r['equity_nd']
        if r['can_double']:
            dt = r['equity_dt']
            dp = r['equity_dp']
            is_beaver = bool(r.get('is_beaver', False))
            should_double = min(dt, dp) > nd
            should_take = dt <= dp
            if should_double:
                if is_beaver:
                    optimal_action = "Double/Beaver"
                else:
                    optimal_action = "Double/Take" if should_take else "Double/Pass"
                optimal_equity = dt if should_take else dp
            else:
                optimal_action = "No Double"
                optimal_equity = nd
        else:
            dt = nd
            dp = _match_dp_equity(away1, away2, cube_value, is_crawford)
            is_beaver = False
            should_double = False
            should_take = dt <= dp
            optimal_action = "No Double"
            optimal_equity = nd

        return CubeActionResult(
            probs=probs,
            cubeless_equity=r['equity_cubeless'],
            equity_nd=nd,
            equity_dt=dt,
            equity_dp=dp,
            should_double=should_double,
            should_take=should_take,
            optimal_equity=optimal_equity,
            optimal_action=optimal_action,
            eval_level=self.eval_level_str,
            is_beaver=is_beaver,
        )

    # -- post_move_analytics ------------------------------------------------

    def post_move_analytics(self, board, cube_owner="centered", cube_value=1,
                            *, away1=0, away2=0, is_crawford=False, jacoby=None):
        """Evaluate a post-move position (after move, before opponent rolls).

        Returns PostMoveAnalysis with cubeless probs/equity and cubeful equity.
        The cubeful equity is the ND cubeful equity from GNUbg (the value of
        the position without any doubling action).

        Args:
            jacoby: Override the instance default. None = use self.jacoby.
                Auto-disabled for match play.
        """
        board = _validate_analysis_board(board)

        j, _ = _normalize_cube_context(
            cube_value, away1, away2, self.jacoby if jacoby is None else jacoby, False,
            cube_owner=cube_owner, is_crawford=is_crawford,
        )

        # Flip board, cube ownership, and match scores to opponent's perspective
        # (opponent is about to roll).
        opp_board = _flip_board(board)
        opp_owner = _flip_cube_owner(cube_owner)
        opp_away1, opp_away2 = away2, away1

        cmd = self._build_preroll_command(opp_board, cube_value, opp_owner,
                                          away1=opp_away1, away2=opp_away2,
                                          is_crawford=is_crawford, jacoby=j)
        output = _run_gnubg(cmd, timeout=self.timeout, gnubg_path=self.gnubg_path)
        r = _parse_eval_single(output, n_plies=self.n_plies)

        # Invert to mover's perspective
        probs = Probabilities.from_list(invert_probs((
            r['p_win'], r['p_gw'], r['p_bw'], r['p_gl'], r['p_bl'],
        )))
        cubeless_eq = -r['equity_cubeless']
        cubeful_eq = -r['equity_nd']

        return PostMoveAnalysis(
            probs=probs,
            cubeless_equity=cubeless_eq,
            cubeful_equity=cubeful_eq,
            eval_level=self.eval_level_str,
        )

    # -- checker_play -------------------------------------------------------

    def checker_play(self, board, die1, die2, cube_value=1, cube_owner="centered",
                     *, away1=0, away2=0, is_crawford=False, jacoby=None):
        """Evaluate all legal moves for a position + dice.

        Returns CheckerPlayResult with moves sorted best-first by cubeful equity
        (tie-broken by cubeless equity, then board).  Uses batch evaluation:
        generates all legal boards, flips each board along with cube ownership
        and match scores to the opponent's perspective, and evaluates them with
        GNUbg ``eval`` in a single subprocess.

        Args:
            jacoby: Override the instance default. None = use self.jacoby.
                Auto-disabled for match play.
        """
        from .board import possible_moves

        board = _validate_analysis_board(board)
        die1, die2 = _validate_dice(die1, die2)

        j, _ = _normalize_cube_context(
            cube_value, away1, away2, self.jacoby if jacoby is None else jacoby, False,
            cube_owner=cube_owner, is_crawford=is_crawford,
        )

        candidates = possible_moves(board, die1, die2)

        if len(candidates) == 0:
            return CheckerPlayResult(
                moves=[], board=list(board), die1=die1, die2=die2,
                eval_level=self.eval_level_str)

        # Evaluate all candidate boards in a single GNUbg subprocess.
        cmd = self._build_batch_postmove_command(
            candidates, cube_value, cube_owner,
            away1=away1, away2=away2, is_crawford=is_crawford, jacoby=j)
        output = _run_gnubg(cmd, timeout=self.timeout, gnubg_path=self.gnubg_path)
        eval_results = _parse_eval_batch(output, n_plies=self.n_plies)

        if len(eval_results) != len(candidates):
            raise ValueError(
                f"Expected {len(candidates)} GNUbg eval results, "
                f"got {len(eval_results)}"
            )

        move_analyses = []
        for cand_board, r in zip(candidates, eval_results, strict=True):
            # Invert to mover's perspective
            probs = Probabilities.from_list(invert_probs((
                r['p_win'], r['p_gw'], r['p_bw'], r['p_gl'], r['p_bl'],
            )))
            cubeless_eq = -r['equity_cubeless']
            cubeful_eq = -r['optimal_equity']

            move_analyses.append(MoveAnalysis(
                board=list(cand_board), equity=cubeful_eq,
                cubeless_equity=cubeless_eq,
                probs=probs, equity_diff=0.0,
                eval_level=self.eval_level_str))

        # Sort best-first by cubeful equity, breaking ties by cubeless equity
        # (saturated -1.000 pass positions) and board representation.
        move_analyses.sort(
            key=lambda m: (-m.equity, -m.cubeless_equity, tuple(m.board))
        )

        # Compute equity_diff relative to best
        best_eq = move_analyses[0].equity
        for m in move_analyses:
            m.equity_diff = m.equity - best_eq

        return CheckerPlayResult(
            moves=move_analyses, board=list(board), die1=die1, die2=die2,
            eval_level=self.eval_level_str)

    # -- command builders ---------------------------------------------------

    @staticmethod
    def _match_prefix(away1, away2, is_crawford):
        """Build GNUbg commands for match context.

        Returns 'new session\\n' for money games (away1==0 and away2==0),
        or 'new match N\\nset score ...\\n[set postcrawford on\\n]' for match play.
        """
        if not away1 and not away2:
            return 'new session\n'
        match_length = max(away1, away2)
        player_score = match_length - away1
        opp_score = match_length - away2
        cmd = f'new match {match_length}\n'
        cmd += f'set score {opp_score} {player_score}\n'
        # Post-Crawford: one player is 1-away and Crawford has already occurred.
        # GNUbg defaults to Crawford when a player first reaches 1-away, so we
        # must explicitly enable post-Crawford play.  During Crawford
        # (is_crawford=True) we don't set this — GNUbg handles it automatically.
        if not is_crawford and (away1 == 1 or away2 == 1):
            cmd += 'set postcrawford on\n'
        return cmd

    @staticmethod
    def _cube_owner_cmd(cube_owner):
        """Return the GNUbg command setting cube ownership from the on-roll POV.

        In GNUbg, player 1 is on roll (``set turn 1``) and player 0 is the
        opponent.
        """
        owner = _resolve_owner_name(cube_owner)
        if owner == "player":
            return 'set cube owner 1\n'
        if owner == "opponent":
            return 'set cube owner 0\n'
        return 'set cube centre\n'

    def _build_preroll_command(self, checkers, cube_value=1, cube_owner="centered",
                               *, away1=0, away2=0, is_crawford=False, jacoby=True):
        """Build a GNUbg command for a pre-roll position evaluation."""
        cmd = self._match_prefix(away1, away2, is_crawford)
        cmd += f'set jacoby {"on" if jacoby else "off"}\n'
        cmd += f'set evaluation chequer eval plies {self.n_plies}\n'
        cmd += f'set evaluation cubedecision eval plies {self.n_plies}\n'
        cmd += f'set cube value {cube_value}\n'
        cmd += self._cube_owner_cmd(cube_owner)

        cmd += f'set board simple {_board_simple_str(checkers)}\n'
        cmd += 'set turn 1\n'
        cmd += 'eval\n'
        return cmd

    def _build_batch_postmove_command(self, boards, cube_value=1,
                                      cube_owner="centered",
                                      *, away1=0, away2=0, is_crawford=False,
                                      jacoby=True):
        """Build a GNUbg command that evaluates multiple post-move positions.

        ``boards``, ``cube_owner``, and ``(away1, away2)`` are given from the
        mover's perspective.  Each board is flipped to the opponent's
        perspective together with flipped cube ownership and swapped match
        scores, and evaluated via GNUbg ``eval`` in a single subprocess.
        """
        opp_owner = _flip_cube_owner(cube_owner)
        opp_away1, opp_away2 = away2, away1
        cmd = self._match_prefix(opp_away1, opp_away2, is_crawford)
        cmd += f'set jacoby {"on" if jacoby else "off"}\n'
        cmd += f'set evaluation chequer eval plies {self.n_plies}\n'
        cmd += f'set evaluation cubedecision eval plies {self.n_plies}\n'
        cmd += f'set cube value {cube_value}\n'
        cmd += self._cube_owner_cmd(opp_owner)

        for board in boards:
            opp_board = _flip_board(board)
            cmd += f'set board simple {_board_simple_str(opp_board)}\n'
            cmd += 'set turn 1\n'
            cmd += 'eval\n'

        return cmd
