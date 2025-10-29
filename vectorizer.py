import numpy as np

class Vectorizer:
    """
        Transform raw data into feature vectors. Support ordinal, numerical and categorical data.
        Also implements feature normalization and scaling.

        TODO: Support numerical, ordinal, categorical, histogram features.
    """
    def __init__(self, feature_config, num_bins=5):
        self.feature_config = feature_config
        self.feature_transforms = {}
        self.is_fit = False
        self.num_bins = num_bins

    _MISSING = {"", " ", "NA", "NaN", "nan", None}

    def _to_float(x):
        if x in _MISSING:
            return np.nan
        try:
            return float(x)
        except Exception:
            return np.nan

    def get_numerical_vectorizer(self, values, verbose=False):
        """
        :return: function to map numerical x to a zero mean, unit std dev normalized score.
        """

        missing = self._MISSING  # capture the class' missing set

        def _to_float(v):
            # treat blanks/NA as missing → NaN
            if v in missing:
                return np.nan
            try:
                return float(v)
            except (TypeError, ValueError):
                return np.nan

        vals = np.array([_to_float(v) for v in values], dtype=float)

        # NaN-safe stats so a single NaN doesn't poison mean/std
        mean = np.nanmean(vals)
        std  = np.nanstd(vals)

        # guards
        if not np.isfinite(mean):
            mean = 0.0
        if (not np.isfinite(std)) or std == 0.0:
            std = 1.0

        def vectorizer(x):
            """
            :param x: numerical value
            Return transformed score

            Hint: this fn knows mean and std from the outer scope
            """
           
            x = _to_float(x)
            if np.isnan(x):
                x = mean
            return (x - mean) / std

        return vectorizer

    def get_histogram_vectorizer(self, values):
        values = np.array(values)
        minimum = np.min(values)
        maximum = np.max(values)
        top_bins = list(np.linspace(minimum, maximum, self.num_bins+1))[1:] # will give 10 bins
        
        def vectorizer(x):
            return_vec = np.zeros(self.num_bins)

            if minimum == maximum:
                return_vec[0] = 1.0
                return return_vec
            
            if x <= minimum:
                return_vec[0] = 1.0
                return return_vec
            if x >= maximum:
                return_vec[-1] = 1.0
                return return_vec
            
            counter = 0
            for boundary in top_bins:
                if x < boundary:
                    return_vec[counter] = 1
                    return return_vec
                counter += 1

                
        
        return vectorizer
    
    def get_ordinal_vectorizer(self, values):
        unique_vals = np.unique(values)
        num_unique = len(unique_vals)
        
        def vectorizer(x):
            return_vec = np.zeros(num_unique)

            pos = max([index if x >= unique_vals[index] else 0 for index in range(num_unique)])
            for index in range(pos+1):
                return_vec[index] = 1

            return return_vec

                
        
        return vectorizer



    def get_categorical_vectorizer(self, values):
        """
        :return: function to map categorical x to one-hot feature vector
        """
        # build vocab in first-seen order, and count frequencies
        unique_vals = []
        seen = {}
        counts = {}
        missing_set = self._MISSING  # use your class' missing set

        def _is_missing(v):
            return (v in missing_set) or (isinstance(v, float) and np.isnan(v))

        for v in values:
            if _is_missing(v):
                continue
            if v not in seen:
                seen[v] = len(unique_vals)
                unique_vals.append(v)
            counts[v] = counts.get(v, 0) + 1

        # probs aligned with unique_vals
        if unique_vals:
            freqs = np.array([counts.get(v, 0) for v in unique_vals], dtype=float)
            probs = freqs / freqs.sum()
        else:
            probs = np.array([], dtype=float)

        # RNG for reproducible sampling; tweak seed if you want
        rng = np.random.default_rng(0)

        def vectorizer(x):
            # one extra slot for "OTHER"
            n = len(unique_vals)
            vec = np.zeros(n + 1, dtype=float)

            if _is_missing(x):
                # imputing missing by sampling from training distribution
                if n > 0:
                    idx = rng.choice(n, p=probs)
                    vec[idx] = 1.0
                else:
                    # no vocab seen at train time; everything is OTHER
                    vec[-1] = 1.0
                return vec

            # seen value → one-hot
            if x in seen:
                vec[seen[x]] = 1.0
                return vec

            # unseen (not in vocab) → OTHER
            vec[-1] = 1.0
            return vec

        return vectorizer

    def fit(self, X):
        """
            Leverage X to initialize all the feature vectorizers (e.g. compute means, std, etc)
            and store them in self.

            This implementation will depend on how you design your feature config.
        """
        

        all_features = list(X[0].keys())


        if self.feature_config:
            wanted = []
            for k in ("numerical", "histogram", "categorical", "ordinal"):
                if k in self.feature_config and self.feature_config[k]:
                    wanted.extend(self.feature_config[k])
            self.feature_order = wanted[:]
        else:
            self.feature_order = all_features[:]     

        feature_num = len(self.feature_order)
        features = self.feature_order[:]
        feature_vectorizers = []        
        self.feature_transforms = {}         

        for i in range(feature_num):
            name = features[i]
            feature_obs = [row[name] for row in X]

            if self.feature_config:
                if "numerical" in self.feature_config and name in self.feature_config["numerical"]:
                    feature_vectorizers.append(self.get_numerical_vectorizer(feature_obs))
                    continue
                if "histogram" in self.feature_config and name in self.feature_config["histogram"]:
                    feature_vectorizers.append(self.get_histogram_vectorizer(feature_obs))
                    continue
                if "categorical" in self.feature_config and name in self.feature_config["categorical"]:
                    feature_vectorizers.append(self.get_categorical_vectorizer(feature_obs))
                    continue
                if "ordinal" in self.feature_config and name in self.feature_config["ordinal"]:
                    feature_vectorizers.append(self.get_ordinal_vectorizer(feature_obs))
                    continue

            is_num = True
            for v in feature_obs:
                if isinstance(v, bool):
                    is_num = False; break
                if not isinstance(v, (int, float, np.floating)) and not (isinstance(v, float) and np.isnan(v)):
                    is_num = False; break

            if is_num:
                obs_no_nan = [v for v in feature_obs if not (isinstance(v, float) and np.isnan(v))]
                if len(set(obs_no_nan)) <= np.sqrt(len(feature_obs)):
                    feature_vectorizers.append(self.get_histogram_vectorizer(feature_obs))
                else:
                    feature_vectorizers.append(self.get_numerical_vectorizer(feature_obs))
            else:
                feature_vectorizers.append(self.get_categorical_vectorizer(feature_obs))

        for i in range(feature_num):
            self.feature_transforms[features[i]] = feature_vectorizers[i]

        self.is_fit = True
        return self


    def transform(self, X):
        """
        For each data point, apply the feature transforms and concatenate the results into a single feature vector.

        :param X: list of dicts, each dict is a datapoint
        """

        if not self.is_fit:
            raise Exception("Vectorizer not intialized! You must first call fit with a training set" )

        transformed_data = []
        
        for obs in X:
            features = [self.feature_transforms[k](obs[k]) for k in self.feature_order]

            row = []
            for piece in features:
                arr = np.atleast_1d(piece)
                row.extend(arr.tolist())
            transformed_data.append(row)

        return np.array(transformed_data)