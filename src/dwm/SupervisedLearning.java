package dwm;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.functions.SMO;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Instance;
import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.supervised.instance.SpreadSubsample;
import java.util.Arrays;
import java.util.Random;

public class SupervisedLearning {

    public Classifier run(Instances data) throws Exception {
        printHeader("STEP 4 - Supervised Learning (10-Fold Stratified CV)");

        // ── 4A: Balance classes if needed ──────────────────────
        Instances trainData = applyBalancingIfNeeded(data);

        // ── 4B: Make normalized copy for SMO ───────────────────
        DataPreprocessing dp = new DataPreprocessing();
        Instances normData = dp.normalize(trainData);
        normData.setClassIndex(normData.numAttributes() - 1);

        // ── 4C: Define the 3 classifiers ───────────────────────
        Classifier[] classifiers = {
            buildRandomForest(),
            buildJ48(),
            buildSMO()
        };
        String[] names = {
            "Random Forest",
            "J48 Decision Tree",
            "SMO (SVM)"
        };

        double     bestAccuracy = -1;
        Classifier bestModel    = null;
        String     bestName     = "";

        // ── 4D: Evaluate each classifier ───────────────────────
        System.out.println();
        for (int i = 0; i < classifiers.length; i++) {

            // SMO needs normalized data; RF and J48 work on original scale
            Instances evalData = names[i].equals("SMO (SVM)")
                    ? normData : trainData;
            evalData.setClassIndex(evalData.numAttributes() - 1);

            System.out.println("+-- " + names[i]
                    + " " + "-".repeat(35 - names[i].length()));

            Evaluation eval = new Evaluation(evalData);
            eval.crossValidateModel(
                    classifiers[i], evalData, 10, new Random(42));

            double acc    = eval.pctCorrect();
            double wPrec  = eval.weightedPrecision();
            double wRec   = eval.weightedRecall();
            double wF1    = eval.weightedFMeasure();
            double rocAUC = eval.weightedAreaUnderROC();

            System.out.printf("  Accuracy        : %.2f%%%n", acc);
            System.out.printf("  Precision (wt.) : %.4f%n",   wPrec);
            System.out.printf("  Recall    (wt.) : %.4f%n",   wRec);
            System.out.printf("  F1-Score  (wt.) : %.4f%n",   wF1);
            System.out.printf("  ROC AUC   (wt.) : %.4f%n",   rocAUC);
            System.out.println("  Confusion Matrix:");
            printConfusionMatrix(eval, evalData);
            System.out.println("+------------------------------------------\n");

            // Track best model
            if (acc > bestAccuracy) {
                bestAccuracy = acc;
                bestModel    = classifiers[i];
                bestName     = names[i];
                bestModel.buildClassifier(evalData);
            }
        }

        System.out.println("*** Best Classifier : " + bestName);
        System.out.printf ("*** Best Accuracy   : %.2f%%%n", bestAccuracy);
        return bestModel;
    }

    // ── Classifier builders ───────────────────────────────────

    private Classifier buildRandomForest() {
        // weka-stable 3.8.x: RandomForest is in weka.classifiers.trees
        RandomForest rf = new RandomForest();
        rf.setNumIterations(100);  // number of trees
        rf.setMaxDepth(0);         // 0 = unlimited depth
        rf.setSeed(42);
        return rf;
    }

    private Classifier buildJ48() {
        J48 j48 = new J48();
        j48.setConfidenceFactor(0.25f);
        j48.setMinNumObj(2);
        j48.setUnpruned(false);
        return j48;
    }
    private Classifier buildSMO() {
    SMO smo = new SMO();
    smo.setC(1.0);
    return smo;
    }

    // ── Class balancing ───────────────────────────────────────

    private Instances applyBalancingIfNeeded(Instances data) throws Exception {
        int[] counts = new int[data.numClasses()];
        for (Instance inst : data)
            counts[(int) inst.classValue()]++;

        int maxCount = Arrays.stream(counts).max().getAsInt();
        int minCount = Arrays.stream(counts).min().getAsInt();
        double ratio = (double) minCount / maxCount;

        System.out.printf("   Class balance ratio: %.2f%n", ratio);

        if (ratio < 0.5) {
            System.out.println("   Imbalance detected. "
                    + "Applying SpreadSubsample...");
            SpreadSubsample sss = new SpreadSubsample();
            sss.setDistributionSpread(1.0);
            sss.setRandomSeed(42);
            sss.setInputFormat(data);
            data = Filter.useFilter(data, sss);
            System.out.println("   Instances after balancing: "
                    + data.numInstances());
        } else {
            System.out.println("   Classes are balanced. No resampling needed.");
        }
        return data;
    }

    // ── Confusion matrix printer ──────────────────────────────

    private void printConfusionMatrix(Evaluation eval, Instances data)
            throws Exception {
        double[][] cm = eval.confusionMatrix();

        System.out.print("                 ");
        for (int j = 0; j < data.numClasses(); j++) {
            String label = data.classAttribute().value(j);
            if (label.length() > 12) label = label.substring(0, 12);
            System.out.printf("%-14s", label);
        }
        System.out.println("<-- predicted");

        for (int i = 0; i < cm.length; i++) {
            String label = data.classAttribute().value(i);
            if (label.length() > 14) label = label.substring(0, 14);
            System.out.printf("  %-15s", label);
            for (double v : cm[i])
                System.out.printf("%-14.0f", v);
            System.out.println();
        }
    }

    static void printHeader(String title) {
        System.out.println("\n=======================================================");
        System.out.println("  " + title);
        System.out.println("=======================================================");
    }
}