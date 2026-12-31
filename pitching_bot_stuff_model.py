from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from ml_helpers import ml_helpers

# Method adapted from PitchingBot by Cameron Grove. Its code is not public, so this follows the write-ups:
# https://library.fangraphs.com/pitching/pitchingbot-pitch-modeling-primer/

# Everything about the pitch except where it goes. *_arm columns are mirrored for lefties, so arm side is positive.
FEATURES = [
    "throws_right", "bats_right", "balls", "strikes", "sz_top", "sz_bot",
    "release_speed", "release_spin_rate", "break_arm", "break_up", "release_x_arm", "release_pos_z",
    "release_extension", "spin_efficiency_est", "axis_deviation", "speed_diff", "break_arm_diff", "break_up_diff",
]
BATTED_BALL_FEATURES = ["is_ground_ball", "is_line_drive"]  # both 0 means a fly ball

# Pitch groups. A cutter is a fastball if it is the pitcher's main one that season, otherwise a breaking ball.
FASTBALLS = ("FF", "SI", "FT", "FC")
GROUPS = {
    "fastball": ("FF", "SI", "FT"),
    "breaking": ("SL", "ST", "SV", "CU", "KC", "CS"),
    "offspeed": ("CH", "FS", "FO", "SC"),
}

# The models for each group, in the order they are trained: target -> which pitches reach it. The target is 1 or 0.
STEPS = {
    "whiff": "swings",
    "foul": "swings with contact",
    "ground_ball": "balls in play",
    "line_drive": "balls in play in the air",
    "ev_90": "balls in play",
    "ev_95": "balls in play hit 90+ mph",
    "ev_100": "balls in play hit 95+ mph",
    "ev_105": "balls in play hit 100+ mph",
}
MODEL_FOLDER = Path(__file__).resolve().parent / "stuff_models"
BATTED_BALLS = ("ground_ball", "line_drive", "fly_ball")
EV_BINS = ("under_90", "90_95", "95_100", "100_105", "105_plus")

IN_PLAY = ("hit_into_play", "hit_into_play_no_out", "hit_into_play_score")
WHIFFS = ("swinging_strike", "swinging_strike_blocked", "foul_tip")  # foul tips are whiffs, as in pitch_sim
NOT_REAL_SWINGS_OR_TAKES = (
    "foul_bunt", "missed_bunt", "bunt_foul_tip", "pitchout", "foul_pitchout", "swinging_pitchout", "intent_ball",
)


class pitching_bot_stuff_model:
    """What a swing at each pitch leads to, from its stuff alone. 8 models for each of 3 pitch groups.

    One step at a time, using Statcast rows from 2020 on (spin axis was not measured directly before that):
        pb = pitching_bot_stuff_model()
        df = pb.add_features(df)          # 1. stuff features and pitch group. Pass whole seasons, not only swings
        df = pb.add_targets(df)           # 2. a 0/1 column for each model, blank if the pitch never got there
        pb.make_folds(df)                 # 3. five folds, each pitcher's season kept whole in one of them
        pb.train(df)                      # 4. tune, cross-validate and train the models in order
        pb.evaluate(df)                   # 5. scores on pitcher-seasons each model did not see
        events = pb.predict_events(df)    # 6. chance of each result if the batter swings
        pb.save_models()                  # 7. saved in the stuff_models folder

    Later, in any notebook: pb = pitching_bot_stuff_model.load_models()

    pb.models holds the final models, trained on every fold. pb.fold_models holds the ones that each left a fold
    out. Both are ml_helpers objects, so pb.models["fastball", "whiff"].plot_shap(rows) works.
    """

    def __init__(self, features=FEATURES, device="cpu", random_state=42):
        """device: "cpu", or "cuda" to use an NVIDIA GPU."""
        self.features = list(features)
        self.device = device
        self.random_state = random_state
        self.folds = None  # (pitcher, game_year) -> fold number
        self.models = {}  # (group, step) -> ml_helpers
        self.fold_models = {}  # (group, step, fold left out) -> ml_helpers

    # Step 1
    def add_features(self, df):
        """Return a copy of df with FEATURES and `pitch_group` added. The index is kept.

        Drops bunts, pitchouts, intentional balls, rows with no speed or movement, and pitch types outside
        GROUPS (knuckleballs, eephuses and position player pitches).
        """
        in_play_bunt = df["events"].isin(["sac_bunt", "sac_bunt_double_play"])
        if "des" in df:
            described = df["des"].astype("string").str.contains(r"\bbunts?\b", case=False).fillna(False).astype(bool)
            in_play_bunt |= described & df["description"].isin(IN_PLAY)
        df = df[~in_play_bunt & ~df["description"].isin(NOT_REAL_SWINGS_OR_TAKES)]
        df = df.dropna(subset=["release_speed", "pfx_x", "pfx_z", "pitch_type", "p_throws", "stand"]).copy()

        arm = np.where(df["p_throws"] == "R", -1, 1)  # Statcast x is from the catcher's view
        df["throws_right"] = (df["p_throws"] == "R").astype(int)
        df["bats_right"] = (df["stand"] == "R").astype(int)
        df["break_arm"] = df["pfx_x"].astype(float) * 12 * arm  # inches
        df["break_up"] = df["pfx_z"].astype(float) * 12
        df["release_x_arm"] = df["release_pos_x"].astype(float) * arm
        self._spin_features(df, arm)
        self._fastball_features(df)
        return df[df["pitch_group"].notna()].copy()

    def _spin_features(self, df, arm):
        """How much of the spin moves the ball, and how far the movement is from where the spin axis points."""
        v = df[["vx0", "vy0", "vz0"]].to_numpy(dtype=float)
        a = df[["ax", "ay", "az"]].to_numpy(dtype=float, copy=True)
        vy_plate = -np.sqrt(v[:, 1] ** 2 - 2 * a[:, 1] * (50 - 17 / 12))  # velocity is measured at y = 50 ft
        t = (vy_plate - v[:, 1]) / a[:, 1]
        v = v + a * t[:, None] / 2  # average velocity on the way to the plate
        a[:, 2] += 32.174  # take gravity out
        speed = np.linalg.norm(v, axis=1)
        magnus = np.linalg.norm(np.cross(a, v), axis=1) / speed  # the part of the acceleration that is not drag

        # Alan Nathan's lift formula, solved for the spin that would cause this movement. It assumes sea level
        # air, so use it to compare pitches, not as Savant's measured active spin.
        lift = np.clip(magnus / (0.0053 * speed ** 2), 0, 0.33)
        spin_needed = 78.92 * speed * 0.166 * np.log(0.336 / (0.336 - lift))
        spin = df["release_spin_rate"].astype(float)
        df["spin_efficiency_est"] = spin_needed / spin.where(spin > 0)

        # Same scale as spin_axis: 180 is straight up, 90 is toward first base
        movement_axis = np.degrees(np.arctan2(df["pfx_x"].astype(float), -df["pfx_z"].astype(float)))
        deviation = (movement_axis - df["spin_axis"].astype(float) + 180) % 360 - 180
        df["axis_deviation"] = deviation * -arm

    def _fastball_features(self, df):
        """The pitch group, and the gap from the pitcher's main fastball in that game.

        The main fastball is the one thrown most that season. If it was not thrown in a game, its season average
        is used. Pitchers with no fastball get blanks, which XGBoost accepts.
        """
        season = [df["pitcher"], df["game_year"]]
        counts = df[df["pitch_type"].isin(FASTBALLS)].groupby(["pitcher", "game_year", "pitch_type"]).size()
        main = counts.sort_values(ascending=False, kind="stable").reset_index()
        main = main.drop_duplicates(["pitcher", "game_year"]).set_index(["pitcher", "game_year"])["pitch_type"]
        main_type = main.reindex(pd.MultiIndex.from_arrays(season)).to_numpy()
        is_main = pd.Series(df["pitch_type"].to_numpy() == main_type, index=df.index)

        for col, name in (("release_speed", "speed"), ("break_arm", "break_arm"), ("break_up", "break_up")):
            value = df[col].astype(float)
            fastball = value.where(is_main)
            game_avg = fastball.groupby([df["pitcher"], df["game_pk"]]).transform("mean")
            season_avg = fastball.groupby(season).transform("mean")
            df[f"{name}_diff"] = value - game_avg.fillna(season_avg)

        group = df["pitch_type"].map({p: g for g, types in GROUPS.items() for p in types}).astype(object)
        cutter = df["pitch_type"] == "FC"
        group[cutter & is_main] = "fastball"
        group[cutter & ~is_main] = "breaking"
        df["pitch_group"] = group

    # Step 2
    def add_targets(self, df):
        """Return a copy of df with one column per model in STEPS, named "y_whiff", "y_foul" and so on.

        1 or 0 if the pitch got that far, blank if it did not. Takes are blank everywhere. Popups are fly balls.
        """
        df = df.copy()
        description, bb_type = df["description"], df["bb_type"]
        ev = df["launch_speed"].astype(float)

        def step(reached, yes):
            return yes.astype(float).where(reached)

        in_play = description.isin(IN_PLAY)
        foul = description.isin(["foul"])
        whiff = description.isin(WHIFFS)
        ground = in_play & bb_type.isin(["ground_ball"])
        liner = in_play & bb_type.isin(["line_drive"])
        fly = in_play & bb_type.isin(["fly_ball", "popup"])
        measured = (ground | liner | fly) & ev.notna()

        df["is_ground_ball"] = ground.astype(int)
        df["is_line_drive"] = liner.astype(int)
        df["y_whiff"] = step(whiff | foul | in_play, whiff)
        df["y_foul"] = step(foul | in_play, foul)
        df["y_ground_ball"] = step(ground | liner | fly, ground)
        df["y_line_drive"] = step(liner | fly, liner)
        df["y_ev_90"] = step(measured, ev >= 90)
        df["y_ev_95"] = step(measured & (ev >= 90), ev >= 95)
        df["y_ev_100"] = step(measured & (ev >= 95), ev >= 100)
        df["y_ev_105"] = step(measured & (ev >= 100), ev >= 105)
        return df

    # Step 3
    def make_folds(self, df, n_splits=5):
        """Put every pitcher-season in one fold, with about the same number of pitches in each fold.

        Every model shares these folds. Making new ones clears any trained models.
        A pitcher's other seasons can land in other folds.
        """
        keys = df[["pitcher", "game_year"]].reset_index(drop=True)
        season = keys.groupby(["pitcher", "game_year"]).ngroup()
        keys["fold"] = -1
        for fold, (_, held_out) in enumerate(GroupKFold(n_splits).split(keys, groups=season)):
            keys.loc[held_out, "fold"] = fold
        self.folds = keys.drop_duplicates(["pitcher", "game_year"]).set_index(["pitcher", "game_year"])["fold"]
        self.models, self.fold_models = {}, {}
        return self.folds

    def _fold_of(self, df):
        """Each row's fold, or -1 for a pitcher-season that was not in make_folds()."""
        if self.folds is None:
            raise ValueError("run make_folds() first")
        keys = pd.MultiIndex.from_arrays([df["pitcher"], df["game_year"]])
        return self.folds.reindex(keys).fillna(-1).to_numpy(dtype=int)

    # Step 4
    def train(self, df, groups=None, steps=None, tune=True, n_iter=20, tune_rows=200_000):
        """Train the models in order, one pitch group at a time. Returns the dict of final models.

        Each one is fitted once per fold with that fold left out, then once on every row.
        groups, steps: lists of names from GROUPS and STEPS to train only those. None trains all 24 models.
        tune: search for settings first, keeping each pitcher-season in one fold. False uses XGBoost's defaults.
        n_iter, tune_rows: passed to ml_helpers.tune(). Lower values are faster.
        """
        fold = pd.Series(self._fold_of(df), index=df.index)
        if (fold < 0).any():
            raise ValueError("df has pitcher-seasons with no fold; run make_folds() on this df first")
        season = df.groupby(["pitcher", "game_year"]).ngroup()
        for group in groups or GROUPS:
            for name in steps or STEPS:
                target = f"y_{name}"
                features = self._features(name)
                keep = (df["pitch_group"] == group) & df[target].notna()
                rows = df.loc[keep, features + [target]].assign(pitcher_season=season[keep])
                row_fold = fold[keep]
                print(f"{group} {name}: {len(rows):,} {STEPS[name]}, {rows[target].mean():.1%} yes")
                ml = self._new_model(name)
                if tune:
                    ml.tune(rows, n_iter=n_iter, tune_rows=tune_rows, group="pitcher_season")
                for k in sorted(self.folds.unique()):
                    fold_ml = self._new_model(name)
                    fold_ml.params = ml.params
                    fold_ml.train(rows[row_fold != k])
                    self.fold_models[group, name, k] = fold_ml
                ml.train(rows)
                self.models[group, name] = ml
        return self.models

    def _new_model(self, name):
        return ml_helpers(self._features(name), f"y_{name}", device=self.device, random_state=self.random_state)

    def _features(self, name):
        """Exit velocity models also see the batted ball type."""
        return self.features + (BATTED_BALL_FEATURES if name.startswith("ev_") else [])

    # Step 5
    def evaluate(self, df):
        """Print each model's cross-validated scores. Pass the df used for training.

        Every pitch is scored by the model that left its pitcher-season out. Scores are averages over the folds,
        weighted by rows. "auc sd" is how much the auc varies from fold to fold. The baseline always guesses the
        average of the training folds.
        """
        print(f"{'':22}{'rows':>10}{'log loss':>10}{'baseline':>10}{'auc':>8}{'auc sd':>8}{'predicted':>11}{'actual':>9}")
        fold = self._fold_of(df)
        for group, name in self.models:
            label, target = f"{group} {name}", f"y_{name}"
            keep = ((df["pitch_group"] == group) & df[target].notna()).to_numpy()
            scores = []
            for k in sorted(self.folds.unique()):
                rows = df.loc[keep & (fold == k), self._features(name) + [target]]
                if rows.empty:
                    continue
                ml = self.fold_models[group, name, k]
                m = ml.evaluate(rows)
                scores.append({
                    "rows": len(rows), "log_loss": m.loc["log_loss", "model"],
                    "baseline": m.loc["log_loss", "baseline"], "auc": m.loc["auc", "model"],
                    "predicted": ml.predict(rows).mean(), "actual": rows[target].mean(),
                })
            if not scores:
                print(f"{label:22}{0:>10}")
                continue
            scores = pd.DataFrame(scores)
            avg = scores.mul(scores["rows"] / scores["rows"].sum(), axis=0).sum()
            print(
                f"{label:22}{scores['rows'].sum():>10,}{avg['log_loss']:>10.4f}{avg['baseline']:>10.4f}"
                f"{avg['auc']:>8.3f}{scores['auc'].std():>8.3f}{avg['predicted']:>11.2%}{avg['actual']:>9.2%}"
            )

    # Step 6
    def predict_events(self, df):
        """Chance of each result if the batter swings, for any pitch from add_features(), takes included.

        17 columns that add up to 1: whiff, foul, and the 15 batted balls, such as "line_drive_95_100".
        Pitcher-seasons used in training are predicted by the models that left them out. New ones are predicted
        by the final models.
        """
        present = [g for g in GROUPS if (df["pitch_group"] == g).any()]
        missing = [(g, s) for g in present for s in STEPS if (g, s) not in self.models]
        if missing:
            raise ValueError(f"train these models first: {missing}")
        columns = ["whiff", "foul"] + [f"{b}_{e}" for b in BATTED_BALLS for e in EV_BINS]
        out = np.full((len(df), len(columns)), np.nan)
        fold = self._fold_of(df)
        for group in present:
            in_group = (df["pitch_group"] == group).to_numpy()
            for k in np.unique(fold[in_group]):
                mask = in_group & (fold == k)
                models = {s: self.models[group, s] if k < 0 else self.fold_models[group, s, k] for s in STEPS}
                out[mask] = self._predict_group(df.loc[mask, self.features], models)[columns].to_numpy()
        return pd.DataFrame(out, index=df.index, columns=columns)

    def _predict_group(self, X, models):
        """Multiply the chances down the tree for pitches of one group. models: step -> ml_helpers."""
        def chance(name, rows=X):
            return models[name].predict(rows).to_numpy(dtype=float)

        whiff, foul = chance("whiff"), chance("foul")
        ground, liner = chance("ground_ball"), chance("line_drive")
        in_play = (1 - whiff) * (1 - foul)
        batted_ball = {"ground_ball": ground, "line_drive": (1 - ground) * liner, "fly_ball": (1 - ground) * (1 - liner)}

        out = {"whiff": whiff, "foul": (1 - whiff) * foul}
        for name, share in batted_ball.items():
            rows = X.assign(is_ground_ball=int(name == "ground_ball"), is_line_drive=int(name == "line_drive"))
            left = in_play * share  # chance of being hit at least this hard
            for ev_bin, harder in zip(EV_BINS, ("ev_90", "ev_95", "ev_100", "ev_105")):
                p = chance(harder, rows)
                out[f"{name}_{ev_bin}"] = left * (1 - p)
                left = left * p
            out[f"{name}_{EV_BINS[-1]}"] = left
        return pd.DataFrame(out, index=X.index)

    # Step 7
    def save_models(self, name="pitching_bot_stuff_model", folder=MODEL_FOLDER):
        """Save the folds and every trained model in one file, folder/name.joblib, and return its path.

        Saving again under the same name replaces the old file. Pass a new name to keep both.
        """
        if not self.models:
            raise ValueError("no trained models to save; run train() first")
        path = Path(folder) / f"{name}.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        print(f"saved {len(self.models)} models to {path}")
        return path

    @staticmethod
    def load_models(name="pitching_bot_stuff_model", folder=MODEL_FOLDER):
        """Load what save_models() saved. Only load files you made yourself."""
        return joblib.load(Path(folder) / f"{name}.joblib")
