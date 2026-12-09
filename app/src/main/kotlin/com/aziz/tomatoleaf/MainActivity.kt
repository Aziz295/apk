package com.aziz.tomatoleaf

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import java.nio.FloatBuffer
import kotlin.math.exp

private const val SIZE = 160 // harus sama dengan IMG saat training
private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)

class MainActivity : Activity() {
    private val env = OrtEnvironment.getEnvironment()
    private lateinit var session: ai.onnxruntime.OrtSession
    private lateinit var labels: List<String>
    private lateinit var image: ImageView
    private lateinit var result: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        session = env.createSession(assets.open("ghostnet_tomato.onnx").readBytes())
        labels = assets.open("labels.txt").bufferedReader().readLines().filter { it.isNotBlank() }

        image = ImageView(this).apply { layoutParams = LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f) }
        result = TextView(this).apply { textSize = 18f; setPadding(32, 32, 32, 32); text = "Pilih foto daun tomat" }
        val pick = Button(this).apply {
            text = "Pilih foto"
            setOnClickListener {
                startActivityForResult(Intent(Intent.ACTION_GET_CONTENT).setType("image/*"), 1)
            }
        }
        setContentView(LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(image); addView(result); addView(pick)
        })
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        val uri = data?.data ?: return
        if (resultCode != RESULT_OK) return
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (bounds.outWidth / (sample * 2) >= SIZE * 2 && bounds.outHeight / (sample * 2) >= SIZE * 2) sample *= 2
        val bmp = contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
        } ?: run { result.text = "Gagal membaca gambar"; return }
        image.setImageBitmap(bmp)
        result.text = classify(bmp)
    }

    private fun classify(bmp: Bitmap): String {
        val px = IntArray(SIZE * SIZE)
        Bitmap.createScaledBitmap(bmp, SIZE, SIZE, true).getPixels(px, 0, SIZE, 0, 0, SIZE, SIZE)
        val buf = FloatArray(3 * SIZE * SIZE) // NCHW, RGB
        for (i in px.indices) for (c in 0..2) {
            val v = (px[i] shr (16 - 8 * c)) and 0xFF
            buf[c * SIZE * SIZE + i] = (v / 255f - MEAN[c]) / STD[c]
        }
        OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())).use { input ->
            session.run(mapOf("input" to input)).use { out ->
                @Suppress("UNCHECKED_CAST")
                val logits = (out[0].value as Array<FloatArray>)[0]
                val e = logits.map { exp((it - logits.max()).toDouble()) }
                val top = e.indices.sortedByDescending { e[it] }.take(3)
                return top.joinToString("\n") { "%s: %.1f%%".format(labels[it], 100 * e[it] / e.sum()) }
            }
        }
    }
}
