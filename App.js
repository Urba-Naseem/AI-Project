import React, { useState } from "react";
import {
  View,
  Text,
  StyleSheet,
  TextInput,
  Image,
  TouchableOpacity,
  ActivityIndicator,
  ScrollView,
} from "react-native";
import * as ImagePicker from "expo-image-picker";
import axios from "axios";

export default function App() {
  const [image, setImage] = useState(null);
  const [symptoms, setSymptoms] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  // ================= IMAGE PICKER =================
  const pickImage = async () => {
    let permission = await ImagePicker.requestMediaLibraryPermissionsAsync();

    if (!permission.granted) {
      alert("Permission required to access gallery");
      return;
    }

    let pickerResult = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ImagePicker.MediaTypeOptions.Images,
      allowsEditing: true,
      quality: 1,
    });

    if (!pickerResult.canceled) {
      setImage(pickerResult.assets[0]);
      setResult(null); // reset result on new image
    }
  };

  // ================= PREDICT FUNCTION =================
  const predictDisease = async () => {
    if (!image) {
      alert("Please select an image");
      return;
    }

    setLoading(true);

const formData = new FormData();

formData.append("image", {
  uri: image.uri,
  name: "plant.jpg",
  type: "image/jpeg",
});

// IMPORTANT: symptoms optional but safe
formData.append("symptoms", symptoms || "");

try {
  const response = await fetch("http://172.21.248.148:5000/predict", {
    method: "POST",
    body: formData,

    headers: {
      Accept: "application/json",
      // ❌ DO NOT SET Content-Type manually
    },
  });

  const data = await response.json();

  console.log("SUCCESS:", data);
  setResult(data);

} catch (error) {
  console.log("FULL ERROR:", error);
  alert("Network request failed");
}

    setLoading(false);
  };

  // ================= SEVERITY COLOR =================
  const getSeverityColor = (level) => {
    if (level === "High") return "red";
    if (level === "Medium") return "orange";
    if (level === "Low") return "green";
    return "#333";
  };

  // ================= UI =================
  return (
    <ScrollView style={styles.container}>
      {/* HEADER */}
      <Text style={styles.title}>🌾 AgroMedic</Text>
      <Text style={styles.subtitle}>
        AI-Powered Expert System for Plant Disease Diagnosis
      </Text>

      {/* IMAGE PICKER */}
      <TouchableOpacity style={styles.imageBox} onPress={pickImage}>
        {image ? (
          <Image source={{ uri: image.uri }} style={styles.image} />
        ) : (
          <Text style={styles.imageText}>Tap to Upload Plant Image</Text>
        )}
      </TouchableOpacity>

      {/* SYMPTOMS */}
      <Text style={styles.label}>Symptoms (Optional)</Text>
      <TextInput
        style={styles.input}
        placeholder="e.g. yellow spots, curling leaves, white powder, slow growth..."
        placeholderTextColor="#999"
        value={symptoms}
        onChangeText={setSymptoms}
        multiline
      />

      {/* BUTTON */}
      <TouchableOpacity style={styles.button} onPress={predictDisease}>
        <Text style={styles.buttonText}>Predict Disease</Text>
      </TouchableOpacity>

      {/* LOADING */}
      {loading && <ActivityIndicator size="large" color="#2e7d32" />}

      {/* EMPTY STATE */}
      {!result && !loading && (
        <Text style={styles.emptyText}>
          Upload an image to get diagnosis
        </Text>
      )}

      {/* RESULT */}
      {result && (
        <View style={styles.card}>
          <Text style={styles.resultTitle}>Diagnosis Result</Text>

          <Text style={styles.resultText}>
            🦠 Disease: {result.disease}
          </Text>

          <Text style={styles.resultText}>
            📊 Confidence: {Math.round(result.confidence * 100)}%
          </Text>

          <Text
            style={[
              styles.resultText,
              { color: getSeverityColor(result.severity) },
            ]}
          >
            ⚠️ Severity: {result.severity}
          </Text>

          <Text style={styles.resultText}>
            🧪 Cause: {result.cause}
          </Text>

          <Text style={styles.resultText}>
            💊 Treatment: {result.treatment}
          </Text>

          <Text style={styles.resultText}>
            🌿 Prevention: {result.prevention}
          </Text>
        </View>
      )}
    </ScrollView>
  );
}

// ================= STYLES =================
const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: "#f4f9f4",
    padding: 20,
  },

  title: {
    fontSize: 32,
    fontWeight: "bold",
    color: "#2e7d32",
    textAlign: "center",
    marginTop: 20,
  },

  subtitle: {
    fontSize: 14,
    color: "#555",
    textAlign: "center",
    marginBottom: 20,
  },

  imageBox: {
    height: 200,
    borderWidth: 2,
    borderColor: "#2e7d32",
    borderRadius: 15,
    justifyContent: "center",
    alignItems: "center",
    backgroundColor: "#e8f5e9",
    marginBottom: 15,
  },

  imageText: {
    color: "#2e7d32",
    fontSize: 16,
  },

  image: {
    width: "100%",
    height: "100%",
    borderRadius: 15,
  },

  label: {
    fontWeight: "600",
    marginBottom: 5,
  },

  input: {
    borderWidth: 1,
    borderColor: "#ccc",
    borderRadius: 10,
    padding: 12,
    marginBottom: 15,
    backgroundColor: "#fff",
    minHeight: 60,
  },

  button: {
    backgroundColor: "#2e7d32",
    padding: 15,
    borderRadius: 10,
    alignItems: "center",
    marginBottom: 20,
  },

  buttonText: {
    color: "#fff",
    fontWeight: "bold",
    fontSize: 16,
  },

  emptyText: {
    textAlign: "center",
    color: "#777",
    marginTop: 10,
  },

  card: {
    backgroundColor: "#fff",
    padding: 15,
    borderRadius: 15,
    elevation: 4,
    marginBottom: 30,
  },

  resultTitle: {
    fontSize: 18,
    fontWeight: "bold",
    marginBottom: 10,
    color: "#2e7d32",
  },

  resultText: {
    fontSize: 14,
    marginBottom: 5,
  },
});