/*
 * Click nbfs://nbhost/SystemFileSystem/Templates/Licenses/license-default.txt to change this license
 * Click nbfs://nbhost/SystemFileSystem/Templates/Classes/Class.java to edit this template
 */
package dwm;

import weka.associations.Apriori;
import weka.core.Instances;

public class AssociationRuleMining {

    public void run(Instances data) throws Exception {
        printHeader("STEP 6 - Association Rule Mining (Apriori)");

        // Discretize numeric attributes into Low/Medium/High
        // Apriori only works on nominal/discrete attributes
        DataPreprocessing dp = new DataPreprocessing();
        Instances discData = dp.discretize(data);
        discData.setClassIndex(discData.numAttributes() - 1);

        System.out.println("   minSupport    = 0.20 (rule must cover 20% of data)");
        System.out.println("   minConfidence = 0.70 (rule must be 70% accurate)");
        System.out.println("   Top 10 rules shown per run\n");

        // ── Rule Set 1: General feature associations ───────────
        // Finds patterns between any attributes
        // Example: high_hearings AND low_unique_activity -> high_rep_ratio
        System.out.println("-- (i) General Feature Associations -------------------");
        System.out.println("   (Rules between any feature combinations)\n");
        runApriori(discData, 0.20, 0.70, false);

        // ── Rule Set 2: Class-association rules ─────────────────
        // Finds patterns that predict the repetitive class label
        // Example: high_hearings AND civil_appeal -> High Repetitive
        System.out.println("\n-- (ii) Class-Association Rules "
                + "(predicting 'repetitive' label) -----");
        System.out.println("   (Rules whose consequent is the class label)\n");
        runApriori(discData, 0.15, 0.65, true);
    }

    private void runApriori(Instances data, double minSupport,
                            double minConfidence, boolean classAssocOnly)
            throws Exception {
        Apriori apriori = new Apriori();
        apriori.setLowerBoundMinSupport(minSupport);
        apriori.setMinMetric(minConfidence);
        apriori.setNumRules(15);
        apriori.setOutputItemSets(false);

        if (classAssocOnly) {
            // Point Apriori to class attribute so rules
            // predict that specific column
            apriori.setClassIndex(data.classIndex());
        }

        apriori.buildAssociations(data);

        // Print only the rules section from output
        String output = apriori.toString();
        String[] lines = output.split("\\r?\\n");
        boolean inRules = false;
        int ruleCount   = 0;
        for (String line : lines) {
            if (line.trim().startsWith("Best rules found:")) {
                inRules = true;
                System.out.println("  " + line.trim());
                continue;
            }
            if (inRules && !line.trim().isEmpty()) {
                System.out.println("  " + line.trim());
                ruleCount++;
                if (ruleCount >= 10) break;
            }
        }
        // Fallback if rule section wasn't found
        if (ruleCount == 0) {
            System.out.println("  No rules found at current "
                    + "support/confidence thresholds.");
            System.out.println("  Full output:\n" + output);
        }
    }

    static void printHeader(String title) {
        System.out.println("\n=======================================================");
        System.out.println("  " + title);
        System.out.println("=======================================================");
    }
}