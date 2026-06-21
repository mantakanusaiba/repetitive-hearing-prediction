/*
 * Click nbfs://nbhost/SystemFileSystem/Templates/Licenses/license-default.txt to change this license
 * Click nbfs://nbhost/SystemFileSystem/Templates/Classes/Class.java to edit this template
 */
package dwm;

/**
 *
 * @author Mantaka Nusaiba
 */
import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.Discretize;
import weka.filters.unsupervised.attribute.Normalize;
import weka.filters.unsupervised.attribute.Remove;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;
import weka.filters.unsupervised.attribute.StringToNominal;

public class DataPreprocessing {

    static final String ARFF_FILE = "data/court_cases_clean.arff";

    /**
     * STEP 2 - Main preprocessing pipeline.
     * Input  : raw Instances straight from CSVLoader
     * Output : clean Instances ready for ML
     */
    public Instances preprocess(Instances raw) throws Exception {
        printHeader("STEP 2 - Data Preprocessing");

        // ── 2A: Remove non-predictive columns ──────────────────
        // case_no       → just an identifier, not a feature
        // filing_date   → date string, not useful directly
        // last_hearing_date → date string, not useful directly
        // We keep case_age_years and avg_gap_days which already
        // capture the date information numerically.
        System.out.println("   [2A] Removing non-predictive ID and date columns...");
        Instances step1 = removeAttributesByName(raw,
                new String[]{"case_no", "filing_date", "last_hearing_date"});
        System.out.println("        Attributes remaining: " + step1.numAttributes());

        // ── 2B: Convert String columns → Nominal ───────────────
        // WEKA's CSVLoader loads text as String type by default.
        // ML algorithms need Nominal (categorical) type.
        // Columns affected: case_type, case_status,
        //                   dominant_activity, repetitive
        System.out.println("   [2B] Converting String attributes to Nominal...");
        StringToNominal strToNom = new StringToNominal();
        strToNom.setAttributeRange("first-last");
        strToNom.setInputFormat(step1);
        Instances step2 = Filter.useFilter(step1, strToNom);
        System.out.print("        Nominal columns now: ");
        for (int j = 0; j < step2.numAttributes(); j++)
            if (step2.attribute(j).isNominal())
                System.out.print(step2.attribute(j).name() + "  ");
        System.out.println();

        // ── 2C: Handle Missing Values ───────────────────────────
        // ReplaceMissingValues fills:
        //   Numeric  → mean of that column
        //   Nominal  → mode (most frequent value) of that column
        System.out.println("   [2C] Replacing missing values...");
        int missingBefore = countMissing(step2);
        ReplaceMissingValues rmv = new ReplaceMissingValues();
        rmv.setInputFormat(step2);
        Instances step3 = Filter.useFilter(step2, rmv);
        int missingAfter = countMissing(step3);
        System.out.println("        Missing values before : " + missingBefore);
        System.out.println("        Missing values after  : " + missingAfter);

        // ── 2D: Set Class Attribute ─────────────────────────────
        // The last column "repetitive" is our target label:
        //   High Repetitive / Moderate Repetitive / Non-Repetitive
        step3.setClassIndex(step3.numAttributes() - 1);
        System.out.println("   [2D] Class attribute set to: '"
                + step3.classAttribute().name() + "'");
        System.out.println("        Class values: "
                + step3.classAttribute().toString());

        System.out.println("\n   Preprocessing complete.");
        System.out.println("   Final dataset: "
                + step3.numInstances() + " instances, "
                + step3.numAttributes() + " attributes.");

        return step3;
    }

    /**
     * Returns a NORMALIZED copy of the dataset.
     * Scales all numeric attributes to range [0, 1].
     * Used by: SMO (SVM) — sensitive to feature scale.
     */
    public Instances normalize(Instances data) throws Exception {
        System.out.println("   [Normalize] Scaling numeric features to [0,1]...");
        Normalize norm = new Normalize();
        norm.setInputFormat(data);
        Instances result = Filter.useFilter(data, norm);
        System.out.println("   [Normalize] Done.");
        return result;
    }

    /**
     * Returns a DISCRETIZED copy of the dataset.
     * Converts numeric attributes to Low / Medium / High bins.
     * Used by: Apriori association rule mining.
     */
    public Instances discretize(Instances data) throws Exception {
        System.out.println("   [Discretize] Converting numeric attributes "
                + "into Low/Medium/High bins...");
        Discretize disc = new Discretize();
        disc.setUseEqualFrequency(true); // equal-frequency binning
        disc.setBins(3);                 // 3 bins per numeric attribute
        disc.setAttributeIndices("first-last");
        disc.setIgnoreClass(true);       // do not discretize class label
        disc.setInputFormat(data);
        Instances result = Filter.useFilter(data, disc);
        System.out.println("   [Discretize] Done.");
        return result;
    }

    /**
     * Removes the class attribute from the dataset.
     * Used before K-Means clustering (unsupervised, no labels).
     */
    public Instances removeClassAttribute(Instances data) throws Exception {
        Remove rm = new Remove();
        rm.setAttributeIndices(String.valueOf(data.classIndex() + 1));
        rm.setInputFormat(data);
        System.out.println("   [RemoveClass] Class attribute removed for clustering.");
        return Filter.useFilter(data, rm);
    }

    // ── Private helpers ───────────────────────────────────────

    private Instances removeAttributesByName(Instances data, String[] names)
            throws Exception {
        for (String name : names) {
            int idx = (data.attribute(name) != null)
                    ? data.attribute(name).index() : -1;
            if (idx >= 0) {
                Remove rm = new Remove();
                rm.setAttributeIndices(String.valueOf(idx + 1)); // 1-based in WEKA
                rm.setInputFormat(data);
                data = Filter.useFilter(data, rm);
            } else {
                System.out.println("        [Info] Column '"
                        + name + "' not found, skipping.");
            }
        }
        return data;
    }

    private int countMissing(Instances data) {
        int count = 0;
        for (int i = 0; i < data.numInstances(); i++)
            for (int j = 0; j < data.numAttributes(); j++)
                if (data.instance(i).isMissing(j)) count++;
        return count;
    }

    static void printHeader(String title) {
        System.out.println("\n=======================================================");
        System.out.println("  " + title);
        System.out.println("=======================================================");
    }
}