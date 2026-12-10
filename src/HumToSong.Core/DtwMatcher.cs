namespace HumToSong.Core;

/// <summary>
/// Subsequence DTW: a hummed fragment may start and end anywhere inside a
/// reference melody, so the first DP row is initialised to 0 (free start)
/// and the answer is the minimum of the last row (free end). The score is
/// normalised by query length so songs of different lengths compare fairly.
/// Lower is better; 0 is a perfect contour match.
/// </summary>
public static class DtwMatcher
{
    private static double StepCost(ContourStep a, ContourStep b)
    {
        // Pitch errors dominate; rhythm is a tiebreaker (hummers rush/drag).
        double pitch = Math.Abs(a.SemitoneDelta - b.SemitoneDelta) * 2.0;
        double rhythm = Math.Abs(Math.Log2(a.DurationRatio / b.DurationRatio));
        return pitch + rhythm;
    }

    public static double SubsequenceDistance(
        IReadOnlyList<ContourStep> query,
        IReadOnlyList<ContourStep> reference)
    {
        if (query.Count == 0) return double.PositiveInfinity;
        if (reference.Count == 0) return double.PositiveInfinity;

        // dp[j] = cost of aligning query[..i] ending at reference[j].
        var prev = new double[reference.Count];
        var curr = new double[reference.Count];

        // i = 0: free start anywhere in the reference.
        for (int j = 0; j < reference.Count; j++)
            prev[j] = StepCost(query[0], reference[j]);

        for (int i = 1; i < query.Count; i++)
        {
            for (int j = 0; j < reference.Count; j++)
            {
                double cost = StepCost(query[i], reference[j]);
                double best = prev[j];                       // match (i-1, j) -> (i, j)
                if (j > 0) best = Math.Min(best, curr[j - 1]); // (i, j-1) -> (i, j)
                if (j > 0) best = Math.Min(best, prev[j - 1]); // diagonal
                curr[j] = cost + best;
            }
            (prev, curr) = (curr, prev);
        }

        // Free end: best alignment anywhere in the reference.
        return prev.Min() / query.Count;
    }

    public static IReadOnlyList<(Melody Song, double Score)> Rank(
        IReadOnlyList<ContourStep> query,
        IEnumerable<Melody> library,
        int top = 5) =>
        library
            .Select(m => (Song: m, Score: SubsequenceDistance(query, m.Contour)))
            .OrderBy(x => x.Score)
            .Take(top)
            .ToList();
}
