package dwm;

import weka.core.AttributeStats;
import weka.core.Instance;
import weka.core.Instances;

public class ExploratoryAnalysis {

    public void analyze(Instances data) throws Exception {
        printHeader("STEP 3 - Exploratory Analysis");

        // Basic counts
        System.out.println("Dataset Summary:");
        System.out.printf("  Total instances : %d%n", data.numInstances());
        System.out.printf("  Total attributes: %d%n", data.numAttributes());
        System.out.printf("  Class column    : %s%n",
                data.classAttribute().name());

        // ── Class Distribution ──────────────────────────────────
        System.out.println("\nClass Distribution:");
        System.out.println("  (Shows how many cases fall in each repetitive category)");
        int[] counts = new int[data.numClasses()];
        for (Instance inst : data)
            counts[(int) inst.classValue()]++;

        for (int i = 0; i < data.numClasses(); i++) {
            double pct = 100.0 * counts[i] / data.numInstances();
            // Simple bar chart using # symbols
            int barLen = (int)(pct / 2);
            String bar = "#".repeat(barLen);
            System.out.printf("  %-22s : %3d (%.1f%%)  %s%n",
                    data.classAttribute().value(i), counts[i], pct, bar);
        }

        // Check balance
        int maxC = 0, minC = Integer.MAX_VALUE;
        for (int c : counts) { if (c > maxC) maxC = c; if (c < minC) minC = c; }
        double balanceRatio = (double) minC / maxC;
        System.out.printf("%n  Balance ratio (min/max): %.2f%n", balanceRatio);
        if (balanceRatio < 0.5)
            System.out.println("  >> WARNING: Class imbalance detected! "
                    + "Balancing will be applied before training.");
        else
            System.out.println("  >> Classes are reasonably balanced.");

        // ── Numeric Attribute Statistics ────────────────────────
        System.out.println("\nNumeric Attribute Statistics:");
        System.out.printf("  %-28s %8s %8s %8s %8s%n",
                "Attribute", "Min", "Max", "Mean", "StdDev");
        System.out.println("  " + "-".repeat(60));
        for (int j = 0; j < data.numAttributes(); j++) {
            if (data.attribute(j).isNumeric()) {
                AttributeStats stats = data.attributeStats(j);
                System.out.printf("  %-28s %8.2f %8.2f %8.2f %8.2f%n",
                        data.attribute(j).name(),
                        stats.numericStats.min,
                        stats.numericStats.max,
                        stats.numericStats.mean,
                        stats.numericStats.stdDev);
            }
        }

        // ── Nominal Attribute Value Counts ──────────────────────
        System.out.println("\nNominal Attribute Value Counts:");
        for (int j = 0; j < data.numAttributes(); j++) {
            if (data.attribute(j).isNominal()
                    && j != data.classIndex()) {
                System.out.println("  " + data.attribute(j).name() + ":");
                AttributeStats stats = data.attributeStats(j);
                for (int v = 0; v < data.attribute(j).numValues(); v++) {
                    System.out.printf("    %-25s : %d%n",
                            data.attribute(j).value(v),
                            stats.nominalCounts[v]);
                }
            }
        }
    }

    static void printHeader(String title) {
        System.out.println("\n=======================================================");
        System.out.println("  " + title);
        System.out.println("=======================================================");
    }
}