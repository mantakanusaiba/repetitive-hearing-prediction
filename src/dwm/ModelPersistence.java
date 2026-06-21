/*
 * Click nbfs://nbhost/SystemFileSystem/Templates/Licenses/license-default.txt to change this license
 * Click nbfs://nbhost/SystemFileSystem/Templates/Classes/Class.java to edit this template
 */
package dwm;
import weka.classifiers.Classifier;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.SerializationHelper;

public class ModelPersistence {

    static final String MODEL_FILE = "models/best_model.model";

    public void run(Classifier model, Instances data) throws Exception {
        printHeader("STEP 7 - Model Persistence");

        // ── Save model to disk ──────────────────────────────────
        SerializationHelper.write(MODEL_FILE, model);
        System.out.println("   Model saved -> " + MODEL_FILE);
        System.out.println("   Model type   : "
                + model.getClass().getSimpleName());

        // ── Load model back from disk ───────────────────────────
        Classifier loaded =
                (Classifier) SerializationHelper.read(MODEL_FILE);
        System.out.println("\n   Model loaded back successfully.");
        System.out.println("   Loaded type  : "
                + loaded.getClass().getSimpleName());

        // ── Demo: predict first 5 instances ────────────────────
        System.out.println("\n   Demo predictions on first 5 instances:");
        System.out.printf("   %-5s  %-22s  %-22s  %s%n",
                "No.", "Actual", "Predicted", "Correct?");
        System.out.println("   " + "-".repeat(60));

        int correct = 0;
        int demo    = Math.min(5, data.numInstances());
        for (int i = 0; i < demo; i++) {
            Instance sample   = data.instance(i);
            double predVal    = loaded.classifyInstance(sample);
            String actual     = data.classAttribute()
                    .value((int) sample.classValue());
            String predicted  = data.classAttribute()
                    .value((int) predVal);
            boolean isCorrect = actual.equals(predicted);
            if (isCorrect) correct++;
            System.out.printf("   %-5d  %-22s  %-22s  %s%n",
                    i + 1, actual, predicted,
                    isCorrect ? "YES" : "NO");
        }
        System.out.println("\n   Correct on demo: " + correct + "/" + demo);
        System.out.println("\n   The saved model file can be reloaded");
        System.out.println("   at any time to predict new cases without retraining.");
    }

    static void printHeader(String title) {
        System.out.println("\n=======================================================");
        System.out.println("  " + title);
        System.out.println("=======================================================");
    }
}