package dwm;
import weka.core.Instances;
import weka.classifiers.Classifier;
import java.io.File;

public class Dwm {

    public static void main(String[] args) throws Exception {

        // Create models folder if it doesn't exist
        new File("models").mkdirs();

        System.out.println("=======================================================");
        System.out.println("   Prediction of Repetitive Hearing Behavior");
        System.out.println("   Data Warehouse & Mining Lab  |  AUST CSE-4142");
        System.out.println("=======================================================\n");

        // STEP 1 - Load CSV and save ARFF
        DataPreparation dataPrep = new DataPreparation();
        Instances rawData = dataPrep.prepare();

        // STEP 2 - Preprocess the raw loaded data
        DataPreprocessing preprocess = new DataPreprocessing();
        Instances data = preprocess.preprocess(rawData);

        // STEP 3 - Exploratory Analysis
        ExploratoryAnalysis ea = new ExploratoryAnalysis();
        ea.analyze(data);

        // STEP 4 - Supervised Learning
        SupervisedLearning sl = new SupervisedLearning();
        Classifier bestModel = sl.run(data);

        // STEP 5 - Unsupervised Learning
        UnsupervisedLearning ul = new UnsupervisedLearning();
        ul.run(data);

        // STEP 6 - Association Rule Mining
        AssociationRuleMining arm = new AssociationRuleMining();
        arm.run(data);

        // STEP 7 - Model Persistence
        ModelPersistence mp = new ModelPersistence();
        mp.run(bestModel, data);

        System.out.println("\n>>> All steps completed successfully.");
    }
}