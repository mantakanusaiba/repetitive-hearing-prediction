/*
 * Click nbfs://nbhost/SystemFileSystem/Templates/Licenses/license-default.txt to change this license
 * Click nbfs://nbhost/SystemFileSystem/Templates/Classes/Class.java to edit this template
 */
package dwm;
import weka.clusterers.SimpleKMeans;
import weka.core.Instances;
import java.util.Arrays;

public class UnsupervisedLearning {

    public void run(Instances data) throws Exception {
        printHeader("STEP 5 - Unsupervised Learning (K-Means Clustering)");

        // Remove class label — clustering is unsupervised
        DataPreprocessing dp = new DataPreprocessing();
        Instances clusterData = dp.removeClassAttribute(data);

        // Normalize so distance calculations are fair across features
        clusterData = dp.normalize(clusterData);

        System.out.println("\n   Running K-Means for K = 2, 3, 4...\n");

        int[] kValues = {2, 3, 4};
        for (int k : kValues) {

            SimpleKMeans kmeans = new SimpleKMeans();
            kmeans.setNumClusters(k);
            kmeans.setSeed(42);
            kmeans.setPreserveInstancesOrder(true); // needed for getAssignments()
            kmeans.buildClusterer(clusterData);

            System.out.println("-- K = " + k
                    + " " + "-".repeat(40));
            System.out.printf("   Within-cluster SSE : %.4f%n",
                    kmeans.getSquaredError());
            System.out.println("   Cluster sizes      : "
                    + Arrays.toString(kmeans.getClusterSizes()));

            // For each cluster find which class label dominates
            int[][] clusterClassCounts = new int[k][data.numClasses()];
            int[] assignments = kmeans.getAssignments();
            for (int i = 0; i < data.numInstances(); i++) {
                int cluster   = assignments[i];
                int classVal  = (int) data.instance(i).classValue();
                clusterClassCounts[cluster][classVal]++;
            }

            System.out.println("   Cluster -> Dominant Class:");
            for (int c = 0; c < k; c++) {
                int domClass = argMax(clusterClassCounts[c]);
                String domLabel = data.classAttribute().value(domClass);
                System.out.printf(
                    "     Cluster %d -> %-22s | counts per class: %s%n",
                    c, domLabel,
                    Arrays.toString(clusterClassCounts[c]));
            }
            System.out.println();
        }

        System.out.println("   Interpretation guide:");
        System.out.println("     Low SSE  = tighter, better-separated clusters");
        System.out.println("     High SSE = loose clusters, less distinct groups");
    }

    private int argMax(int[] arr) {
        int maxIdx = 0;
        for (int i = 1; i < arr.length; i++)
            if (arr[i] > arr[maxIdx]) maxIdx = i;
        return maxIdx;
    }

    static void printHeader(String title) {
        System.out.println("\n=======================================================");
        System.out.println("  " + title);
        System.out.println("=======================================================");
    }
}